// Portions adapted from NVIDIA PhysX convexMeshCorrelate.cu. See LICENSE-PhysX.txt.
#include "minimum.cuh"

namespace {
constexpr unsigned corCapacity = 8192;
constexpr unsigned corGroups = corCapacity / 32;
constexpr unsigned corWarps = 16;
constexpr unsigned corUsed = 0x80000000;
static_assert(MULTIMANIFOLD_MAX_MANIFOLDS == 4 && SUBMANIFOLD_MAX_CONTACTS == 6);

__device__ __forceinline__ unsigned lowest(float v, unsigned m) {
    float best = warpMinimum(v, m);
    unsigned hits = __ballot_sync(FULL_MASK, v == best) & m;
    return hits & -hits;
}

// The non-PCM convex/triangle path keeps four initial cluster centers,
// one contact per nonempty cluster, then two additional deepest contacts.
__device__ __forceinline__ unsigned reduceSix(PxVec3 raw, float separation, PxVec3 normal, unsigned all, float bias) {
    PxVec3 p = raw - normal * raw.dot(normal);
    unsigned a = lowest(-separation, all);
    auto p0 = shuffle(FULL_MASK, p, __ffs(a) - 1);
    unsigned b = lowest(-(p0 - p).magnitude(), all & ~a);
    auto p1 = shuffle(FULL_MASK, p, __ffs(b) - 1);
    float d = normal.cross(p1 - p0).dot(p - p0);
    unsigned c = lowest(-d, all & ~(a | b));
    unsigned e = lowest(d, all & ~(a | b | c));
    unsigned seeds = a | b | c | e;
    float s = (seeds & (1u << threadIdx.x)) ? separation - bias : separation;
    int label = -1;
    float best = FLT_MAX;
    unsigned left = seeds;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        auto pt = shuffle(FULL_MASK, p, __ffs(left) - 1);
        float r = (p - pt).magnitudeSquared();
        if (r < best) { best = r; label = i; }
        left &= left - 1;
    }
    unsigned result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        result |= lowest(s, all & __ballot_sync(FULL_MASK, i == label));
    result |= lowest(s, all & ~result);
    result |= lowest(s, all & ~result);
    return result;
}

struct GroupLookup {
    // PhysX stores at most seven contacts per triangle in this path.
    // Flatten just the current group to avoid a search per contact.
    unsigned first[32 * 7], triangle[32 * 7];
};
struct Dense {
    // rows contains the source index in bits 4..30, contact count
    // in the low bits, and a flag for previously assigned triangles.
    unsigned rows[corCapacity];
    unsigned masks[4][corGroups];
    GroupLookup lookup[4];
    unsigned count[corWarps];
    unsigned best[corWarps];
    float depth[corWarps];
    PxVec3 normal[4];
    unsigned invalid;
};
static_assert(sizeof(Dense) <= 46 * 1024);

// Choose the same minimum as a single warp visiting columns in lane
// order, with the first row in a column winning a tie within that lane.
__device__ __forceinline__ void choose(float& depth, unsigned& rank) {
    float best = warpMinimum(depth, FULL_MASK);
    rank = __reduce_min_sync(FULL_MASK, best == depth ? rank : ~0u);
    depth = best;
}

// Each contact patch gets a warp. The 32-triangle boundaries, compaction
// order and retained lanes are part of PhysX's numerical reduction order.
__device__ __noinline__ void gather(
    const ConvexMeshPair& pair, const ConvexTriNormalAndIndex* nic, const ConvexTriContacts* contacts,
    const ConvexTriContact* tempConvexTriContacts, float clusterBias, PxgPersistentContactMultiManifold& out,
    Dense& sh, unsigned n) {
    unsigned patch = threadIdx.y;
    unsigned lane = threadIdx.x;
    auto& group = sh.lookup[patch];
    auto normal = sh.normal[patch];
    PxVec3 point(0.f);
    float sep = 0.f;
    unsigned triangle = 0, kept = 0;
    bool active = false;
    for (unsigned row = 0; row < n; row += 32) {
        unsigned mask = sh.masks[patch][row / 32];
        if (!mask) continue;
        unsigned num = 0, first = 0, tri = 0;
        if (mask & (1u << lane)) {
            unsigned packed = sh.rows[row + lane] & ~corUsed;
            unsigned index = packed >> 4;
            num = packed & 7;
            first = contacts[index].index;
            tri = ConvexTriNormalAndIndex::getTriangleIndex(nic[index].index);
        }
        unsigned sum = warpScan<AddOpPxU32, PxU32>(FULL_MASK, num);
#pragma unroll
        for (unsigned j = 0; j < 7; ++j) {
            if (j >= num) break;
            group.first[sum - num + j] = first + j;
            group.triangle[sum - num + j] = tri;
        }
        unsigned total = __shfl_sync(FULL_MASK, sum, 31);
        __syncwarp();
        for (unsigned c = 0; c < total;) {
            unsigned empty = ~kept;
            unsigned j = c + warpScanExclusive(empty, lane);
            if ((empty & (1u << lane)) && j < total) {
                float4 v = tempConvexTriContacts[group.first[j]].contact_sepW;
                point = PxVec3(v.x, v.y, v.z);
                sep = v.w;
                triangle = group.triangle[j];
                active = true;
            }
            kept = __ballot_sync(FULL_MASK, active);
            c += __popc(empty);
            if (__popc(kept) > 6)
                kept = reduceSix(point, sep, normal, kept, clusterBias);
            active = kept & (1u << lane);
        }
        __syncwarp();
    }
    if (!lane) out.mNbContacts[patch] = __popc(kept);
    if (kept & (1u << lane)) {
        auto& cp = out.mContacts[patch][warpScanExclusive(kept, lane)];
        PxVec3 nor = ldS(pair.aToB).rotate(normal);
        cp.normal = -nor;
        cp.pointA = point;
        cp.pointB = ldS(pair.aToB).transform(point) + nor * sep;
        cp.penetration = sep;
        cp.triIndex = triangle;
    }
}

__device__ bool denseCorrelate(
    const ConvexMeshPair& pair, const PxReal* depths, const ConvexTriNormalAndIndex* nic,
    const ConvexTriContacts* contacts, const ConvexTriContact* tempConvexTriContacts,
    float clusterBias, PxgPersistentContactMultiManifold* output, Dense& sh) {
    unsigned lane = threadIdx.x, warp = threadIdx.y;
    unsigned t = 32 * warp + lane;
    constexpr unsigned threads = corWarps * 32;
    unsigned n = 0;
    if (!t) sh.invalid = 0;
    __syncthreads();
    // Preserve the original indices. No writes to PhysX buffers until
    // this layout is known to fit. The ordinary SDK handles overflow.
    for (unsigned i = 0; i < pair.count; i += threads) {
        unsigned idx = i + t;
        unsigned nc = 0;
        if (idx < pair.count && depths[idx] != FLT_MAX) {
            nc = ConvexTriNormalAndIndex::getNbContacts(nic[idx].index);
            if (nc > 7 || !isfinite(depths[idx])) atomicExch(&sh.invalid, 1u);
        }
        unsigned bits = __ballot_sync(FULL_MASK, nc);
        if (!lane) sh.count[warp] = __popc(bits);
        __syncthreads();
        unsigned x = lane < corWarps ? sh.count[lane] : 0;
        __syncthreads();
        unsigned sum = warpScan<AddOpPxU32, PxU32>(FULL_MASK, x);
        unsigned offset = __shfl_sync(FULL_MASK, sum - x, warp);
        unsigned rank = n + offset + warpScanExclusive(bits, lane);
        n += __shfl_sync(FULL_MASK, sum, corWarps - 1);
        if (n > corCapacity) return false;
        if (nc) sh.rows[rank] = (idx << 4) | nc;
    }
    __syncthreads();
    if (sh.invalid) return false;
    if (!n) {
        // Empty results are indexed by pair, populated ones by cmIndex.
        if (!t) output[blockIdx.x].mNbManifolds = 0;
        return true;
    }
    // Discover planes serially, using the entire block to classify each
    // group of triangles. Then reduce independent patches in parallel.
    unsigned patches = 0;
    while (patches < 4) {
        // Rank by lane first, then by row within that lane. The depth
        // comparison below is strict so ties within a thread stay stable.
        float depth = FLT_MAX;
        unsigned rank = ~0u;
        for (unsigned j = t; j < n; j += threads) {
            unsigned row = sh.rows[j];
            if (!(row & corUsed)) {
                float d = depths[row >> 4];
                if (d < depth) {
                    depth = d;
                    rank = lane * corGroups + j / 32;
                }
            }
        }
        choose(depth, rank);
        if (!lane) {
            sh.depth[warp] = depth;
            sh.best[warp] = rank;
        }
        __syncthreads();
        depth = lane < corWarps ? sh.depth[lane] : FLT_MAX;
        rank = lane < corWarps ? sh.best[lane] : ~0u;
        choose(depth, rank);
        if (rank == ~0u) break;
        unsigned j0 = rank / corGroups + (rank % corGroups) * 32;
        PxVec3 normal = nic[sh.rows[j0] >> 4].normal;
        __syncthreads();
        if (!t) sh.normal[patches] = normal;
        for (unsigned j = t; j < ((n + 31) & ~31u); j += threads) {
            bool ok = false;
            if (j < n) {
                unsigned row = sh.rows[j];
                if (!(row & corUsed) && nic[row >> 4].normal.dot(normal) > PATCH_ACCEPTANCE_EPS) {
                    ok = true;
                    sh.rows[j] = row | corUsed;
                }
            }
            unsigned mask = __ballot_sync(FULL_MASK, ok);
            if (!lane) sh.masks[patches][j / 32] = mask;
        }
        ++patches;
        __syncthreads();
    }
    if (warp < patches)
        gather(pair, nic, contacts, tempConvexTriContacts, clusterBias, output[pair.cmIndex], sh, n);
    if (warp == 0) {
        PxAlignedTransform x = pair.aToB;
        PxAlignedTransform_WriteWarp(&output[pair.cmIndex].mRelativeTransform, x);
        if (!lane) output[pair.cmIndex].mNbManifolds = patches;
    }
    return true;
}
} // namespace
