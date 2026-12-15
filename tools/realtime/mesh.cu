// Portions adapted from NVIDIA PhysX convexMeshMidphase.cu.
// See LICENSE-PhysX.txt for the copyright notice and BSD terms.
#include "mesh.inl"

#pragma nv_diag_suppress 20054

#include "minimum.cuh"
__device__ __forceinline__ unsigned quickMin(float v, unsigned m, float& best) {
    best = warpMinimum(v, m);
    return __ffs(__ballot_sync(FULL_MASK, v == best) & m) - 1;
}
__device__ __forceinline__ unsigned quickMax(float v, unsigned m, float& best) {
    unsigned res = quickMin(-v, m, best);
    best = -best;
    return res;
}
#include "reduce.inl"

struct Workspace {
    PxgContactManagerInput indices, local;
    PxsCachedTransform pose[2];
    PxgShape geometry[2];
    float distances[2], bias;
    bool prepared;

    int counts[2][256];
    int n[2];
    Contact tmp[2][65536];
    int order[2][65536];
    unsigned numPatches;
    bool supported;
    unsigned cells[128][1024];
    PxVec4 normals[128][1024];
    unsigned numBatches;
    unsigned creation[128];
    Patch patches[128];
    unsigned masks[128][128][32];
    unsigned pairs[128 * 128];
    unsigned nPairs;

    PxVec4 pos[128][1024];
};

static_assert(sizeof(Workspace) <= 16 * 1024 * 1024);
static_assert(MAX_MESH_MESH_PATCHES2 == 128 && MESH_MESH_CONTACT_LIMIT == 6);

// Run the PhysX triangle tests independently, then recover their original
// traversal order with two exclusive scans. Both meshes contain an SDF,
// so no triangle can enter the one-sided mesh refinement queue.
static __device__ void evaluate(const PxsCachedTransform& transform0, const PxsCachedTransform& transform1,
                                const PxgTriangleMesh& mesh0, const PxgTriangleMesh& mesh1,
                                const PxgShape& shape0, const PxgShape& shape1, const float contactDistance,
                                Workspace* ws) {
    const PxTransform aToB = transform1.transform.transformInv(transform0.transform);
    const unsigned outer = blockIdx.y;
    const unsigned ind = blockIdx.x * blockDim.x + threadIdx.x;
    const auto& tm = outer == 0 ? mesh0 : mesh1;
    const auto& dm = outer == 0 ? mesh1 : mesh0;
    const auto& sc0 = outer == 0 ? shape0.scale : shape1.scale;
    const auto& sc1 = outer == 0 ? shape1.scale : shape0.scale;
    const auto pose = outer == 0 ? aToB : aToB.getInverse();
    const float scale = PxMin(sc1.scale.x, PxMin(sc1.scale.y, sc1.scale.z));
    const float cullScale = contactDistance / scale;
    __shared__ __align__(16) char storage[sizeof(SparseSDFTexture)];
    SparseSDFTexture& sdfTexture = reinterpret_cast<SparseSDFTexture&>(*storage);
    if (!threadIdx.x) sdfTexture.initialize(dm);
    __syncthreads();
    bool use = false;
    if (ind < tm.numTris) {
        PxVec3 v0, v1, v2;
        getTriangleVertices(tm.indices, tm.trimeshVerts, sc0, pose, ind, 0, v0, v1, v2);
        const PxReal third = 1.f / 3.f;
        PxVec3 centroid = (v0 + v1 + v2) * third;
        float dist = PxSdfDistance(sdfTexture, shape2Vertex(centroid, sc1.scale, sc1.rotation));
        float radius =
            PxSqrt(PxMax((v0 - centroid).magnitudeSquared(),
                         PxMax((v1 - centroid).magnitudeSquared(), (v2 - centroid).magnitudeSquared())));
        radius /= scale;
        use = dist < (radius + cullScale);
    }
    PxU32 total;
    PxU32 offset = threadBlockScanExclusive<8>(use, total);
    if (!threadIdx.x) ws->counts[outer][blockIdx.x] = total;
    if (!use) return;
    Contact contact;

    if (outer == 0) {
        PxVec3 v0, v1, v2;
        getTriangleVertices(mesh0, shape0.scale, aToB, ind, 0, v0, v1, v2);
        v0 = shape2Vertex(v0, shape1.scale.scale, shape1.scale.rotation);
        v1 = shape2Vertex(v1, shape1.scale.scale, shape1.scale.rotation);
        v2 = shape2Vertex(v2, shape1.scale.scale, shape1.scale.rotation);

        PxVec3 dir;
        PxReal sep = doTriangleSDFCollision(sdfTexture, v0, v1, v2, contact.pos, dir, cullScale);

        contact.pos = vertex2Shape(contact.pos, shape1.scale.scale, shape1.scale.rotation);

        if (sep < cullScale) {
            dir = vertex2ShapeNormalVector(dir, shape1.scale.scale, shape1.scale.rotation);
            PxReal m = dir.magnitudeSquared();
            if (m > 0.0f) {
                m = 1.0f / PxSqrt(m);
                sep = sep * m;
                dir = dir * m;
            }
            contact.candidateContact = sep < contactDistance;
            if (contact.candidateContact) {
                contact.separation = sep;
                contact.normal = -dir;
            }
        }
    } else {
        uint4 inds = mesh1.indices[ind];
        PxVec3 v0 =
            vertex2Shape(PxLoad3(mesh1.trimeshVerts[inds.x]), shape1.scale.scale, shape1.scale.rotation);
        PxVec3 v1 =
            vertex2Shape(PxLoad3(mesh1.trimeshVerts[inds.y]), shape1.scale.scale, shape1.scale.rotation);
        PxVec3 v2 =
            vertex2Shape(PxLoad3(mesh1.trimeshVerts[inds.z]), shape1.scale.scale, shape1.scale.rotation);

        PxVec3 dir;
        PxReal sep = doTriangleSDFCollision(
            sdfTexture, shape2Vertex(aToB.transformInv(v0), shape0.scale.scale, shape0.scale.rotation),
            shape2Vertex(aToB.transformInv(v1), shape0.scale.scale, shape0.scale.rotation),
            shape2Vertex(aToB.transformInv(v2), shape0.scale.scale, shape0.scale.rotation), contact.pos, dir,
            cullScale);

        contact.pos = aToB.transform(vertex2Shape(contact.pos, shape0.scale.scale, shape0.scale.rotation));

        if (sep < cullScale) {
            dir = vertex2ShapeNormalVector(dir, shape0.scale.scale, shape0.scale.rotation);

            PxReal m = dir.magnitudeSquared();
            if (m > 0.0f) {
                m = 1.0f / PxSqrt(m);
                sep = sep * m;
                dir = dir * m;
            }
            contact.candidateContact = sep < contactDistance;

            if (contact.candidateContact) {
                contact.separation = sep;
                contact.normal = aToB.rotate(dir);
            }
        }
    }

    ws->tmp[outer][blockIdx.x * 256 + offset] = contact;
}
// The SDK has just integrated the bodies. Snapshot the next pair of
// transforms now, on its update stream. The auxiliary stream never reads
// the live transforms or contact buffers while a reset can change them.
extern "C" __global__ void capturePair(const PxsCachedTransform* cache, Workspace* ws) {
    unsigned i = threadIdx.x;
    if (i < 2) ws->pose[i] = cache[i ? ws->indices.transformCacheRef1 : ws->indices.transformCacheRef0];
}
extern "C" __global__ __launch_bounds__(256, 1) void computeCandidates(MESH_ARGS) {
    bool ahead = !cmInputs;
    if (ahead) {
        cmInputs = &ws->local;
        transformCache = ws->pose;
        gpuShapes = ws->geometry;
        contactDistances = ws->distances;
    }
    if (!threadIdx.x && !blockIdx.x && !blockIdx.y) ws->prepared = ahead;
#include "read_pair.inl"
    bool supported = mesh0.mTexObject && mesh1.mTexObject && mesh0.numTris <= 65536 && mesh1.numTris <= 65536;
    if (!threadIdx.x && !blockIdx.x && !blockIdx.y) ws->supported = supported;
    if (!supported || !overlaps[0]) {
        if (!threadIdx.x) ws->counts[blockIdx.y][blockIdx.x] = 0;
        return;
    }
    if (doFirst)
        evaluate(transform1, transform0, mesh1, mesh0, shape1, shape0, contactDistance, ws);
    else
        evaluate(transform0, transform1, mesh0, mesh1, shape0, shape1, contactDistance, ws);
}
extern "C" __global__ __launch_bounds__(256, 1) void indexCandidates(MESH_ARGS) {
    int outer = blockIdx.x;
    int ti = threadIdx.x;
    unsigned n = ws->counts[outer][ti], total;
    unsigned start = threadBlockScanExclusive<8>(n, total);
    if (!ti) ws->n[outer] = total;
    __shared__ unsigned lo[256], cnt[256];
    lo[ti] = start;
    cnt[ti] = n;
    __syncthreads();
    for (unsigned j = ti / 32; j < 256; j += 8) {
        for (unsigned i = ti % 32; i < cnt[j]; i += 32) ws->order[outer][lo[j] + i] = j * 256 + i;
    }
}
__device__ __forceinline__ int coord(float v) { return max(1, min(30, __float2int_rd(v * 14.f + 16.f))); }
__device__ __forceinline__ unsigned cellOffset(const PxVec3& v) { return coord(v.y) + 32 * coord(v.z); }

// Build a conservative list of possible directions for each batch.
// For squared lengths <= 1.00005, dot > .9995 implies squared distance
// < .0011. Each bin is 1/14 wide, so considering all 26 neighbors is
// sufficient. Fall back to testing all directions for outliers.
extern "C" __global__ __launch_bounds__(256, 1) void filterCandidates(MESH_ARGS) {
    if (!ws->supported || !overlaps[0]) return;
    unsigned b = blockIdx.x, lane = threadIdx.x;
    unsigned first = (ws->n[0] + 1023) / 1024;
    unsigned outer = b >= first;
    unsigned start = (outer ? b - first : b) * 1024;
    unsigned n = ws->n[outer];
    if (start >= n) return;
    for (unsigned i = lane; i < 4096; i += 256) ws->masks[i / 32][b][i % 32] = 0;
    __shared__ unsigned mask[1024];
    for (unsigned i = lane; i < 1024; i += 256) mask[i] = 0;
    __shared__ unsigned unsafe;
    if (!lane) unsafe = 0;
    __syncthreads();
    for (unsigned i = lane; i < 1024; i += 256) {
        Contact c;
        if (i + start < n) c = ws->tmp[outer][ws->order[outer][start + i]];
        ws->pos[b][i] = PxVec4(c.pos, c.separation);
        ws->normals[b][i] = PxVec4(c.normal, c.candidateContact ? c.separation : FLT_MAX);
        if (c.candidateContact) {
            if (c.normal.magnitudeSquared() > 1.00005f) atomicExch(&unsafe, 1u);
            unsigned bits = 7u << (coord(c.normal.x) - 1);
            unsigned offset = cellOffset(c.normal);
#pragma unroll
            for (int j = -1; j <= 1; j++) {
#pragma unroll
                for (int k = -1; k <= 1; k++) atomicOr(mask + offset + 32 * j + k, bits);
            }
        }
    }
    __syncthreads();
    for (unsigned i = lane; i < 1024; i += 256) ws->cells[b][i] = unsafe ? ~0u : mask[i];
}

// Process batches in PhysX order. One warp resolves the ordered
// strict/loose rules for existing patches. A loose match only consumes
// a contact when this patch has at least one remaining strict match.
// The deepest remaining contact supplies each new patch normal.
extern "C" __global__ __launch_bounds__(1024, 1) void assignContacts(MESH_ARGS) {
    __shared__ unsigned strict[128][32], loose[128][32];
    __shared__ int enabled[128], nb;
    __shared__ unsigned cells[1024], nkey[128], nbit[128];
    __shared__ PxVec3 normals[128];
    __shared__ unsigned leftover[32], nWarp[32];
    __shared__ float minSeps[32];
    unsigned lane = threadIdx.x & 31;
    unsigned warp = threadIdx.x / 32;
    unsigned np = 0;
    unsigned b = 0, npairs = 0;
    for (int outer = 0; outer < 2 && ws->supported && overlaps[0]; outer++) {
        unsigned n = ws->n[outer];
        for (unsigned i = 0; i < n; i += 1024, ++b) {
            PxVec4 cn = ws->normals[b][threadIdx.x];
            Contact c;
            c.normal = cn.getXYZ();
            c.separation = cn.w;
            c.candidateContact = cn.w < FLT_MAX;
            cells[threadIdx.x] = ws->cells[b][threadIdx.x];
            __syncthreads();
            if (!warp) {
                unsigned count = 0;
#pragma unroll
                for (unsigned j = 0; j < 128; j += 32) {
                    unsigned p = j + lane;
                    bool possible = p < np && (!nbit[p] || (cells[nkey[p]] & nbit[p]));
                    unsigned keep = __ballot_sync(FULL_MASK, possible);
                    if (possible) enabled[count + warpScanExclusive(keep, lane)] = p;
                    count += __popc(keep);
                }
                if (!lane) nb = count;
            }
            __syncthreads();
            unsigned remaining = __ballot_sync(FULL_MASK, c.candidateContact);
            if (!lane) leftover[warp] = remaining;
#pragma unroll 4
            for (unsigned j = 0; j < nb; ++j) {
                unsigned p = enabled[j];
                float d = c.normal.dot(normals[p]);
                unsigned m1 = __ballot_sync(FULL_MASK, d > PATCH_ACCEPTANCE_EPS3);
                unsigned m2 = __ballot_sync(FULL_MASK, d > PATCH_ACCEPTANCE_EPS2);
                if (!lane) {
                    strict[p][warp] = m1;
                    loose[p][warp] = m2;
                }
            }
            __syncthreads();
            if (!warp) {
                unsigned m = leftover[lane];
#pragma unroll 8
                for (unsigned j = 0; j < nb; ++j) {
                    unsigned p = enabled[j];
                    unsigned hit = m & strict[p][lane];
                    if (__any_sync(FULL_MASK, hit)) {
                        m &= ~loose[p][lane];
                        if (!lane) ws->pairs[npairs] = p * 128 + b;
                        npairs++;
                    }
                    ws->masks[p][b][lane] = hit;
                }
                leftover[lane] = m;
            }
            __syncthreads();
            remaining = leftover[warp];
            while (np < 128) {
                float v = c.separation;
                unsigned minI = quickMin(v, remaining, v);
                if (!lane) {
                    minSeps[warp] = v;
                    nWarp[warp] = remaining;
                }
                __syncthreads();
                v = minSeps[lane];
                unsigned minB = quickMin(v, FULL_MASK, v);
                if (!nWarp[minB]) break;
                bool chosen = warp == minB && lane == minI;
                if (chosen) {
                    normals[np] = c.normal;
                    nkey[np] = cellOffset(c.normal);
                    nbit[np] = c.normal.magnitudeSquared() <= 1.00005f ? 1u << coord(c.normal.x) : 0;
                    ws->patches[np].Normal = c.normal;
                    ws->creation[np] = b;
                }
                __syncthreads();
                float d = c.normal.dot(normals[np]);
                unsigned hit = remaining & __ballot_sync(FULL_MASK, d > PATCH_ACCEPTANCE_EPS3 || chosen);
                if (!lane) ws->masks[np][b][warp] = hit;
                remaining &= ~__ballot_sync(FULL_MASK, d > PATCH_ACCEPTANCE_EPS2);
                if (!threadIdx.x) ws->pairs[npairs] = np * 128 + b;
                ++npairs;
                ++np;
                __syncthreads();
            }
            __syncthreads();
        }
    }
    if (!threadIdx.x) {
        ws->numPatches = np;
        ws->nPairs = npairs;
        ws->numBatches = b;
    }
}

// The in-warp reduction is independent of previous batches. Process
// only the patch/batch pairs that received a strict match.
extern "C" __global__ __launch_bounds__(256, 1) void firstReduce(MESH_ARGS) {
    unsigned lane = threadIdx.x % 32;
    unsigned w = threadIdx.x / 32;
    for (unsigned j = blockIdx.x; j < ws->nPairs * 4; j += gridDim.x) {
        unsigned pair = ws->pairs[j / 4];
        unsigned p = pair / 128;
        unsigned b = pair % 128;
        unsigned wi = (j % 4) * 8 + w;
        unsigned m = ws->masks[p][b][wi];
        if (__popc(m) > 6) {
            PxVec4 pt = ws->pos[b][wi * 32 + lane];
            auto normal = ws->patches[p].Normal;
            auto pos = pt.getXYZ();
            float sep = pt.w;
            unsigned k = rapidReduce2<true, true, 6, false>(pos, sep, normal, m, clusterBias);
            if (!lane) ws->masks[p][b][wi] = k;
        }
    }
}

// One warp per patch. Preserve lane order and prepend the retained
// points from the previous batch before each reduction.
extern "C" __global__ __launch_bounds__(32, 1) void reducePatches(MESH_ARGS) {
    unsigned p = blockIdx.x;
    if (p >= ws->numPatches) return;
    __shared__ PxVec4 pts[198];
    __shared__ Patch patch[1];
    unsigned lane = threadIdx.x;
    auto normal = ws->patches[p].Normal;
    if (!lane) patch[0].PointCount = 0;
    __syncwarp();
    unsigned start = ws->creation[p];
    unsigned end = ws->numBatches;
    for (unsigned b = start; b < end; b++) {
        unsigned mask = ws->masks[p][b][lane];
        unsigned active = __ballot_sync(FULL_MASK, mask);
        if (!active) continue;
        unsigned n = patch[0].PointCount;
        if (lane < n) pts[lane] = patch[0].KeepPoints[lane];
        unsigned count = __popc(mask);
        unsigned prefix = count;
#pragma unroll
        for (unsigned i = 1; i < 32; i <<= 1) {
            unsigned before = __shfl_up_sync(FULL_MASK, prefix, i);
            if (lane >= i) prefix += before;
        }
        // At most six contacts survive each warp. Each lane here emits
        // the ordered sequence from one source warp into its own range.
        unsigned offset = n + prefix - count;
#pragma unroll
        for (int j = 0; j < 6; ++j) {
            if (mask) {
                pts[offset + j] = ws->pos[b][lane * 32 + __ffs(mask) - 1];
                mask &= mask - 1;
            }
        }
        n += __shfl_sync(FULL_MASK, prefix, 31);
        __syncwarp();
        reduceSelected(b == start, 0, n, normal, clusterBias, pts, patch);
        __syncwarp();
    }
    if (!lane) {
        ws->patches[p].PointCount = patch[0].PointCount;
        ws->patches[p].Deepest = patch[0].Deepest;
    }
    if (lane < patch[0].PointCount) ws->patches[p].KeepPoints[lane] = patch[0].KeepPoints[lane];
}
__device__ bool sameGeometry(const PxgShape& a, const PxgShape& b) {
    return a.hullOrMeshPtr == b.hullOrMeshPtr && a.scale.scale == b.scale.scale &&
           a.scale.rotation == b.scale.rotation;
}
extern "C" __global__ __launch_bounds__(1024, 1) void emitContacts(MESH_ARGS) {
#include "read_pair.inl"
    const auto& a = doFirst ? transform1 : transform0;
    const auto& b = doFirst ? transform0 : transform1;
    const auto& sa = doFirst ? shape1 : shape0;
    const auto& sb = doFirst ? shape0 : shape1;
    // The other kernels affect private memory only. If the pair, its pose
    // or either shape changed, use the SDK result for this collision.
    __shared__ int valid;
    if (!threadIdx.x) {
        const auto& last = ws->indices;
        bool match =
            !ws->prepared ||
            (overlaps[0] && clusterBias == ws->bias && last.transformCacheRef0 == transformCacheRef0 &&
             last.transformCacheRef1 == transformCacheRef1 && last.shapeRef0 == shapeRef0 &&
             last.shapeRef1 == shapeRef1 && ws->pose[0].transform == transform0.transform &&
             ws->pose[1].transform == transform1.transform &&
             ws->distances[0] + ws->distances[1] == contactDistance &&
             sameGeometry(ws->geometry[0], shape0) && sameGeometry(ws->geometry[1], shape1));
        valid = match && ws->supported;
        ws->indices = npWorkItem;
        ws->local = npWorkItem;
        ws->local.shapeRef0 = ws->local.transformCacheRef0 = 0;
        ws->local.shapeRef1 = ws->local.transformCacheRef1 = 1;
        ws->geometry[0] = shape0;
        ws->geometry[1] = shape1;
        ws->distances[0] = contactDistances[transformCacheRef0];
        ws->distances[1] = contactDistances[transformCacheRef1];
        ws->bias = clusterBias;
    }
    __syncthreads();
    if (!valid) {
        doTriangleTriangleCollision(
            a, b, doFirst ? mesh1 : mesh0, doFirst ? mesh0 : mesh1, sa, sb, contactDistance, doFirst, 0,
            cmOutputs, materials, contactStream, patchStream, patchAndContactCounters, touchChangeFlags,
            patchChangeFlags, startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
            contactBytesLimit, forceBytesLimit, clusterBias, overlaps[0]);
        return;
    }
    __shared__ Patch patches[128];
    if (threadIdx.x < ws->numPatches) patches[threadIdx.x] = ws->patches[threadIdx.x];
    __syncthreads();
    writePatchesAndContacts<32>(a, b, sa, sb, doFirst, 0, cmOutputs, materials, contactStream, patchStream,
                                patchAndContactCounters, touchChangeFlags, patchChangeFlags,
                                startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
                                contactBytesLimit, forceBytesLimit, ws->numPatches, patches);
}
