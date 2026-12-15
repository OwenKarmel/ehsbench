// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
#include "midphase.inl"
#include "RadixSort.cuh"

#pragma nv_diag_suppress 20054

namespace {
constexpr unsigned leafLimit = 32768;
// The bench meshes are rigid. Cache only the immutable BV32 topology.
// Bounds, transforms, overlaps and contact generation remain live.
struct Topology {
    unsigned long long mesh;
    unsigned count, parent[leafLimit / 32], order[leafLimit];
};
static_assert(16 * sizeof(Topology) <= (4 << 20));
struct MidPair {
    const Topology* topology;
    PxVec3 lo, hi;
    MidphaseScratch scratch;
    PxVec3 center;
    unsigned mesh, begin;
    unsigned first[leafLimit];
    unsigned mask[leafLimit], prefix[leafLimit];
};
static_assert(16 * sizeof(MidPair) <= (16 << 20));

// The SDK visits children in descending order using a stack. Pop runs
// of leaves together and defer their triangle tests to a second kernel.
__device__ unsigned listLeaves(MidphaseScratch& scratch, Topology& result) {
    unsigned lane = threadIdx.x;

    auto* tree = scratch.bv32PackedNodes;
    int* stack = scratch.sBv32Nodes;
    unsigned top = 0, nodeId = 0, count = 0;
    while (true) {
        auto& node = tree[nodeId];
        bool hit = lane < node.mNbNodes;
        unsigned index = 0;
        if (hit) {
            index = node.isLeaf(lane) ? (nodeId << 6) | (lane << 1) | 1 : node.getChildOffset(lane) << 6;
            if (!(index & 1)) result.parent[index >> 6] = (nodeId << 6) | (lane << 1);
        }
        unsigned mask = __ballot_sync(FULL_MASK, hit);
        __syncwarp();
        if (hit) stack[top + warpScanExclusive(mask, lane)] = index;
        top += __popc(mask);
        __syncwarp();
        while (top) {
            unsigned item = lane < top ? stack[top - 1 - lane] : 0;
            unsigned run = __clz(__brev(~__ballot_sync(FULL_MASK, item & 1)));
            if (!run) break;
            if (lane < run) result.order[count + lane] = item;
            top -= run;
            count += run;
        }
        if (!top) return count;
        nodeId = stack[--top] >> 6;
    }
}

// Compute a prefix sum in increasing lane order. Every lane receives
// the block total too. The input block size must be a multiple of 32.
__device__ __forceinline__ unsigned scan(unsigned v, unsigned& total) {
    __shared__ unsigned sums[32];
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32, x = v;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        unsigned lo = __shfl_up_sync(FULL_MASK, x, i);
        if (lane >= i) x += lo;
    }
    if (lane == 31) sums[warp] = x;
    __syncthreads();
    unsigned y = lane < blockDim.x / 32 ? sums[lane] : 0;
    __syncthreads();
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        unsigned lo = __shfl_up_sync(FULL_MASK, y, i);
        if (lane >= i) y += lo;
    }
    total = __shfl_sync(FULL_MASK, y, 31);
    unsigned base = __shfl_sync(FULL_MASK, y, warp - 1);
    return x - v + (warp ? base : 0);
}
} // namespace

extern "C" __global__ void listTriangles(MID_ARGS, Topology* cache) {
    __shared__ unsigned storage[MIDPHASE_WARPS_PER_BLOCK][WARP_SIZE * 16];
    auto* s_warpScratch = reinterpret_cast<MidphaseScratch*>(storage[threadIdx.y]);
    unsigned maxPairs = calculateMaxPairs(stackSizeBytes, numContactManagers);
    // The SDK prefix opens the per-manager and full-contact-generation
    // branches. Cached manifolds never enter the triangle query.
#include "bounds.inl"
    MidphaseTreeTraverser query(s_warpScratch, aabb_trimeshVertexSpace, shapeCoMInTrimeshVertexSpace,
                                reinterpret_cast<uint4*>(stackPtr), stackOffset, cmIdx, shapeRef1, maxPairs);
    auto& ws = work[cmIdx];
    unsigned slot = 16;
    if (reinterpret_cast<const uint4*>(trimeshShape.hullOrMeshPtr)->w <= leafLimit / 32) {
        auto key = reinterpret_cast<unsigned long long>(s_warpScratch->bv32PackedNodes);
        for (unsigned j = 0; j < 16; ++j) {
            unsigned long long prev = 0;
            if (!idxInWarp) prev = atomicCAS(&cache[j].mesh, 0ull, key);
            prev = __shfl_sync(FULL_MASK, prev, 0);
            if (prev && prev != key) continue;
            if (!prev) {
                unsigned n = listLeaves(*s_warpScratch, cache[j]);
                if (!idxInWarp) cache[j].count = n;
            }
            slot = j;
            break;
        }
    }
    if (slot < 16) {
        if (!idxInWarp) {
            ws.topology = cache + slot;
            ws.lo = query.pMin;
            ws.hi = query.pMax;
            ws.scratch.bv32PackedNodes = s_warpScratch->bv32PackedNodes;
            ws.center = shapeCoMInTrimeshVertexSpace;
            ws.mesh = shapeRef1;
            ws.scratch.trimeshVerts = s_warpScratch->trimeshVerts;
            ws.scratch.trimeshTriIndices = s_warpScratch->trimeshTriIndices;
            ws.scratch.meshToWorld = s_warpScratch->meshToWorld;
            ws.scratch.trimeshScale = s_warpScratch->trimeshScale;
            ws.scratch.center = s_warpScratch->center;
            ws.scratch.inflatedExtents = s_warpScratch->inflatedExtents;
        }

    } else {
        // Above the workspace bound, use the SDK's full traversal.
        bv32TreeTraversal<MidphaseTreeTraverser, MIDPHASE_WARPS_PER_BLOCK>(s_warpScratch->bv32PackedNodes,
                                                                           s_warpScratch->sBv32Nodes, query);
        if (!idxInWarp) {
            work[cmIdx].topology = nullptr;
            auto& info = cvxTrimeshPair[cmIdx];
            unsigned n = query.nbPairsPerCM;
            info.aToB = s_warpScratch->shapeToMeshNoScale;
            info.materialIndices =
                make_uint2(s_warpScratch->shape_materialIndex, s_warpScratch->trimeshShape_materialIndex);
            info.cmIndex = cmIdx;
            info.count = n;
            info.startIndex = n ? atomicAdd(midphasePairsNum, n) : ~0u;
            info.roundedStartIndex = n ? atomicAdd(midphasePairsNumPadded, ((n + 3) & ~3u) * 2) : ~0u;
        }
        return;
    }
}
if (!idxInWarp) {
    if (!fullContactGen) work[cmIdx].topology = nullptr;
    auto& info = cvxTrimeshPair[cmIdx];
    info.aToB = s_warpScratch->shapeToMeshNoScale;
    info.materialIndices =
        make_uint2(s_warpScratch->shape_materialIndex, s_warpScratch->trimeshShape_materialIndex);
    info.cmIndex = cmIdx;
    info.count = fullContactGen ? 0 : CONVEX_TRIMESH_CACHED;
    info.startIndex = info.roundedStartIndex = ~0u;
}
}
}

extern "C" __global__ void testTriangles(MID_ARGS) {
    auto& ws = work[blockIdx.y];
    auto* s_warpScratch = &ws.scratch;
    const auto& shapeCoMInTrimeshVertexSpace = ws.center;
    if (!ws.topology) return;
    auto& topology = *ws.topology;
    unsigned lane = threadIdx.x % 32;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bool hit = i < topology.count;
    unsigned first = 0, length = 0;
    if (hit) {
        unsigned pos = topology.order[i];
        const auto& leaf = ws.scratch.bv32PackedNodes[pos >> 6];
        first = leaf.getPrimitiveStartIndex((pos >> 1) & 31);
        length = leaf.getNbReferencedPrimitives((pos >> 1) & 31);
        // Test every ancestor, preserving even boundary-case rejections.
        for (;;) {
            const auto& node = ws.scratch.bv32PackedNodes[pos >> 6];
            unsigned child = (pos >> 1) & 31;
            auto a = PxLoad3(reinterpret_cast<const float4&>(node.mMin[child]));
            auto b = PxLoad3(reinterpret_cast<const float4&>(node.mMax[child]));
            hit = !(a.x > ws.hi.x || a.y > ws.hi.y || a.z > ws.hi.z || b.x < ws.lo.x || b.y < ws.lo.y ||
                    b.z < ws.lo.z);
            if (!hit || !(pos >> 6)) break;
            pos = topology.parent[pos >> 6];
        }
        if (!hit) ws.mask[i] = 0;
    }
    // Each lane tested one leaf. Assign its triangles to the whole warp.
    unsigned active = __ballot_sync(FULL_MASK, hit);
    while (active) {
        unsigned next = __ffs(active) - 1;
        unsigned start = __shfl_sync(FULL_MASK, first, next);
        unsigned n = __shfl_sync(FULL_MASK, length, next);
        unsigned primitiveIndex = lane < n ? start + lane : ~0u;
#include "triangle.inl"
        unsigned mask = __ballot_sync(FULL_MASK, primitiveIntersects);
        if (lane == next) {
            ws.first[i] = start;
            ws.mask[i] = mask;
        }
        active &= active - 1;
    }
}

extern "C" __global__ void countTriangles(MID_ARGS) {
    auto& ws = work[blockIdx.x];
    if (!ws.topology) return;
    unsigned base = 0;
    for (unsigned b = 0; b < ws.topology->count; b += blockDim.x) {
        unsigned i = b + threadIdx.x, total;
        unsigned offset = scan(i < ws.topology->count ? __popc(ws.mask[i]) : 0, total);
        if (i < ws.topology->count) ws.prefix[i] = base + offset;
        base += total;
    }
    if (threadIdx.x == 0) {
        auto& info = cvxTrimeshPair[blockIdx.x];
        unsigned begin = atomicAdd(stackOffset, base);
        ws.begin = begin;
        unsigned capacity = calculateMaxPairs(stackSizeBytes, numContactManagers);
        unsigned n = begin < capacity ? min(base, capacity - begin) : 0;
        info.count = n;
        info.startIndex = n ? atomicAdd(midphasePairsNum, n) : ~0u;
        info.roundedStartIndex = n ? atomicAdd(midphasePairsNumPadded, ((n + 3) & ~3u) * 2) : ~0u;
    }
}

extern "C" __global__ void emitTriangles(MID_ARGS) {
    unsigned cm = blockIdx.y;
    auto& ws = work[cm];
    if (!ws.topology) return;
    unsigned lane = threadIdx.x % 32, warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    for (unsigned i = warp; i < ws.topology->count; i += gridDim.x * blockDim.x / 32) {
        unsigned m = ws.mask[i];
        if (m & (1u << lane)) {
            unsigned j = ws.prefix[i] + __popc(m & ((1u << lane) - 1));
            if (j < cvxTrimeshPair[cm].count)
                reinterpret_cast<uint4*>(stackPtr)[ws.begin + j] =
                    make_uint4(cm, ws.first[i] + lane, j, ws.mesh);
        }
    }
}

// Convex-triangle keys are unique triangle IDs with bit 31 set for
// immediate contacts. Enumerate the two ordered bit sets. Fall back
// to the original radix sort for other key ranges or duplicate keys.
extern "C" __global__ void orderTriangles(ConvexMeshPair* info, unsigned** indices, unsigned n) {
    if (blockIdx.x >= n) return;
    auto& pair = info[blockIdx.x];
    unsigned count = pair.count;
    if (!count || count == CONVEX_TRIMESH_CACHED) return;
    unsigned* keys = *indices + pair.roundedStartIndex;
    __shared__ unsigned bits[4096];
    unsigned t = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 8; i++) bits[i * 512 + t] = 0;
    __syncthreads();
    for (unsigned i = t; i < count; i += 512) {
        unsigned k = keys[i];
        if (!(k & 0x7fff0000u)) atomicOr(bits + (k >> 31) * 2048 + ((k & 65535) >> 5), 1u << (k & 31));
    }
    __syncthreads();
    unsigned sub[8], val[8], sum = 0, total;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        val[i] = bits[t * 8 + i];
        sub[i] = sum;
        sum += __popc(val[i]);
    }
    unsigned offset = scan(sum, total);
    if (total != count) {
        if (t < 32) {
            auto* input = reinterpret_cast<uint4*>(keys);
            unsigned len = (count + 3) / 4;
            radixSortSingleWarpKeysOnly<1>(input, count, len, input + len, 8);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        unsigned m = val[i], idx = offset + sub[i];
        while (m) {
            keys[idx++] = ((t >> 8) << 31) | ((t & 255) * 256 + i * 32 + __ffs(m) - 1);
            m &= m - 1;
        }
    }
}

// PhysX normally assigns a warp to each convex-mesh pair. Many pairs have
// thousands of candidates and no contacts. Rule out the all-empty case with
// the full block, keeping the SDK's ordered compaction for every other pair.
#include "correlate.inl"

extern "C" __global__ void correlatePairs(CORRELATE_ARGS) {
    unsigned id = blockIdx.x;
    if (id >= numPairs) return;
    const auto& pair = pairs[id];
    if (pair.count == CONVEX_TRIMESH_CACHED) return;
    if (pair.count >= 256) {
        const auto* depths = *depthsPtr + pair.startIndex;
        unsigned found = 0;
        for (unsigned i = threadIdx.x + threadIdx.y * 32; i < pair.count; i += blockDim.y * 32)
            found |= depths[i] != FLT_MAX;
        if (!__syncthreads_or(found)) {
            if (!threadIdx.x && !threadIdx.y) output[id].mNbManifolds = 0;
            return;
        }
    }
    if (threadIdx.y) return;
    __shared__ __align__(16) char scratch[sizeof(Scratch)];
    correlate(pairs, normalAndIndexPtr, contactsPtr, depthsPtr, tempCountAndOffsetBuffer,
              reinterpret_cast<Scratch*>(scratch), output, cmOutputs, numPairs, clusterBias,
              tempConvexTriContacts, pTempContactIndex);
}
