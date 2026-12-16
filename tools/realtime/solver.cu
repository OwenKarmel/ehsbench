// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
#include "sdk.inl"

using Core = PxgSolverCoreDesc;
using Shared = PxgSolverSharedDesc<IterativeSolveDataTGS>;
using Art = PxgArticulationCoreDesc;
using Batch = PxgBlockConstraintBatch;
using Vec = PxVec3;
using V = Cm::UnAlignedSpatialVector;
#define DEV __device__ __forceinline__

// Matches the launch parameters in launch.cpp. The inverse timestep is the
// one passed to the SDK kernel. sharedDesc.stepInvDtF32 can differ by 1 ulp.
struct Inputs {
    Art* a;
    Core* d;
    Shared* s;
    Vec g;
    int loops;
    float bias, invDt;
};

constexpr unsigned maxTouches = 20;
struct Touch {
    unsigned batch, slot, arm, link;
};

struct Plan {
    unsigned unsupported, loops, contacts;
    uint2 index[256];
    unsigned moving;
    Touch touch[maxTouches];
};
static_assert(sizeof(Plan) <= 4096);

#include "rigid.cuh"
#include "arm.cuh"
#include "grasp.cuh"
#include "island.cuh"

DEV bool supportedPatch(const IterativeSolveDataTGS& w, const Batch& b, unsigned lane) {
    if (b.constraintType != PxgSolverConstraintDesc::eCONTACT) return false;
    auto& h = w.blockContactHeaders[b.mConstraintBatchIndex];
    auto& f = w.blockFrictionHeaders[b.mConstraintBatchIndex];
    unsigned nf = f.numFrictionConstr[lane];
    return h.numNormalConstr[lane] <= 6 && nf <= 4 && nf % 2 == 0 && h.restitutionXdt[lane] >= 0.f;
}

DEV bool supportedArm(Art* a, unsigned i) {
    const auto& body = a->mArticulationBlocks[0];
    if (body.mNumLinks[i] < 2 || body.mNumLinks[i] > maxLinks || body.mTotalDofs[i] >= maxLinks || body.mNumMimicJoints[i] ||
        body.mNumFixedTendons[i] || body.mNumSpatialTendons[i] || body.mTotalSelfConstraintCount ||
        (body.mFlags[i] & PxArticulationFlag::eFIX_BASE) || body.mStateDirty[i])
        return false;
    unsigned n = body.mNumLinks[i], dof = 0;
    unsigned fork = a->mArticulationLinkBlocks[n-1].mParents[i];
    if (fork >= n-1) return false;
    for (unsigned j = 1; j < n; ++j) {
        auto& link = a->mArticulationLinkBlocks[j];
        if (link.mParents[i] != min(j-1, fork) || link.mNbStaticJoints[i]) return false;
        if (!link.mDofs[i]) continue;
        if (link.mDofs[i] != 1 || link.mJointOffset[i] != dof || dof >= body.mTotalDofs[i]) return false;
        if (link.mJointType[i] != PxArticulationJointType::eREVOLUTE_UNWRAPPED &&
            link.mJointType[i] != PxArticulationJointType::ePRISMATIC) return false;
        auto& q = a->mArticulationDofBlocks[dof++];
        auto& c = q.mConstraintData;
        if (q.mMotion[i] != PxArticulationMotion::eLIMITED || c.mMaxEffort[i] > 0.f) return false;
    }
    return dof == body.mTotalDofs[i];
}

// Decide before skipping any launch. A scene that does not match this
// specialization continues through the unmodified SDK solver.
extern "C" __global__ void inspect(Inputs in, Plan* plan) {
    unsigned t = threadIdx.x;
    __shared__ unsigned total, moving, bad;
    if (!t) total = moving = bad = 0;
    auto& d = *in.d;
    auto& i = d.islandContextPool[0];
    unsigned n = d.numSolverBodies;
    if (d.numIslands != 1 || n < 2 || n > NB || d.numSlabs < 32 || d.numSlabs > SLABS || d.numBatches > 256 ||
        d.numArticBatches > maxTouches || (d.numArticBatches && !in.a) || i.mBodyStartIndex != 1 ||
        i.mBodyCount != n - 1 || i.mNumPartitions != 1 || i.mBatchStartIndex ||
        i.mNumPositionIterations < 3 || i.mNumVelocityIterations != 1 || i.mArticulationCount > 2 ||
        i.mSelfArtiBatchCount || (!in.a && i.mArticulationCount != 0) ||
        (in.a && (in.a->nbArticulations != i.mArticulationCount ||
                  !in.a->isExternalForcesEveryTgsIterationEnabled))) {
        if (!t) plan->unsupported = 1;
        return;
    }
    auto& w = in.s->iterativeData;
    __syncthreads();
    if (t < i.mArticulationCount && !supportedArm(in.a, t)) atomicOr(&bad, 2u);
    if (t < n - 1) {
        auto& body = d.mBodySimBufferDeviceData[d.solverBodyDataPool[t + 1].islandNodeIndex.index()];
        float4 l = body.externalLinearAcceleration, a = body.externalAngularAcceleration;
        unsigned count = d.mRigidStaticContactCounts[t];
        if (body.lockFlags || l.x || l.y || l.z || a.x || a.y || a.z || d.mRigidStaticJointCounts[t] ||
            count > 32)
            atomicOr(&bad, 4u);
        unsigned end = 0;
        for (int j = 0; j < n - 1; j++) end += d.mRigidStaticContactCounts[j];
        if (end > 48) atomicOr(&bad, 4u);
    }
    unsigned id = t / 32, k = t % 32;
    if (id < n - 1 && k < d.mRigidStaticContactCounts[id]) {
        auto& b = w.blockConstraintBatch[d.mRigidStaticContactStartIndices[id] + k];
        if (!supportedPatch(w, b, __popc(b.mask & ((1u << id) - 1)))) atomicOr(&bad, 8u);
    }
    // A batch can contain independent contacts from both arms. A slab
    // may be shared between arms but cannot update the same link tree or
    // the same rigid velocity slot twice. Preserve each arm's slab order.
    if (t < d.numArticBatches) {
        unsigned ci = d.numBatches + t;
        const auto& b = w.blockConstraintBatch[ci];
        unsigned size = b.mDescStride;
        unsigned stride = (d.numBatches + d.numArticBatches) * 192;
        if (!size || size > maxTouches || b.constraintType != PxgSolverConstraintDesc::eARTICULATION_CONTACT)
            atomicOr(&bad, 256u);
        else {
            atomicAdd(&moving, size);
            const auto& h = w.blockContactHeaders[b.mConstraintBatchIndex];
            const auto& f = w.blockFrictionHeaders[b.mConstraintBatchIndex];
            for (unsigned u = 0; u < size; ++u) {
                bool first = b.bodyANodeIndex[u].isArticulation();
                unsigned arm = first ? b.bodyAIndex[u] : b.bodyBIndex[u];
                unsigned rigid = first ? b.bodyBIndex[u] : b.bodyAIndex[u];
                unsigned link = (first ? b.bodyANodeIndex[u] : b.bodyBNodeIndex[u]).articulationLinkId();
                unsigned slot = first ? b.remappedBodyBIndex[u] : b.remappedBodyAIndex[u];
                unsigned nf = f.numFrictionConstr[u];
                if (first == b.bodyBNodeIndex[u].isArticulation() || !rigid || rigid >= n ||
                    arm >= i.mArticulationCount || link >= in.a->mArticulationBlocks[0].mNumLinks[arm] ||
                    slot < stride || decode(slot - stride) / d.numSlabs != rigid - 1 ||
                    h.numNormalConstr[u] > 6 || nf > 4 || nf % 2 || h.restitutionXdt[u] < 0.f)
                    atomicOr(&bad, 256u);
                unsigned rank = 0;
                for (unsigned j = 0; j < d.numArticBatches; j++) {
                    const auto& other = w.blockConstraintBatch[d.numBatches + j];
                    for (unsigned v = 0; v < other.mDescStride && v < maxTouches; ++v) {
                        if (j == t && v == u) continue;
                        unsigned slab = other.slabId[v];
                        bool a = other.bodyANodeIndex[v].isArticulation();
                        unsigned oi = a ? other.bodyAIndex[v] : other.bodyBIndex[v];
                        unsigned os = a ? other.remappedBodyBIndex[v] : other.remappedBodyAIndex[v];
                        if ((slab == b.slabId[u] && arm == oi) || os == slot) atomicOr(&bad, 256u);
                        if (oi < arm || (oi == arm && (slab < b.slabId[u] ||
                            (slab == b.slabId[u] && (j < t || (j == t && v < u)))))) ++rank;
                    }
                }
                if (rank < maxTouches) plan->touch[rank] = Touch{ci, u, arm, link};
            }
        }
    }
    if (t < d.numBatches) {
        auto& b = w.blockConstraintBatch[t];
        unsigned base = atomicAdd(&total, (unsigned)b.mDescStride);
        for (unsigned j = 0; j < b.mDescStride && base + j < 256; ++j) {
            unsigned x = b.bodyAIndex[j], y = b.bodyBIndex[j];
            unsigned stride = (d.numBatches + d.numArticBatches) * 192;
            unsigned ix = decode(b.remappedBodyAIndex[j] - stride),
                     iy = decode(b.remappedBodyBIndex[j] - stride);
            if (!supportedPatch(w, b, j) || !x || !y || x >= n || y >= n || ix / d.numSlabs != x - 1 ||
                iy / d.numSlabs != y - 1)
                atomicOr(&bad, 16u);
            plan->index[base + j] = make_uint2(t, j);
        }
    }
    __syncthreads();
    if (!t) {
        plan->loops = i.mNumPositionIterations - 2;
        plan->contacts = total;
        plan->moving = moving;
        if (moving > maxTouches) bad |= 256u;
        plan->unsupported = bad | (total > (d.numArticBatches ? 192u : 256u) ? 32u : 0u);
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void solve(Inputs in, const Plan* plan) {
    if (in.d->numArticBatches) {
        if (!blockIdx.x) solveRigids<true>(in, plan);
    } else if (!blockIdx.x)
        solveRigids<false>(in, plan);
    else if (in.a && blockIdx.x <= in.a->nbArticulations)
        solveArm(in, blockIdx.x - 1);
}

#include "tree.cuh"
#include "tree_partitions.cuh"
#include "tree_static.cuh"
#include "fixed_solver.cuh"
#include "projections.cuh"
