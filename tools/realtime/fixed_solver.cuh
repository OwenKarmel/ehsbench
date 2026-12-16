// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// Guard every raw SDK array used by the fixed-base path. Only single-island
// trees with no free-base, self, tendon, or joint-batch solves qualify.
DEV bool treeContact(const IterativeSolveDataTGS& w, const Batch& b) {
    if (b.constraintType != PxgSolverConstraintDesc::eARTICULATION_CONTACT) return false;
    unsigned slot = b.mConstraintBatchIndex;
    auto& h = w.blockContactHeaders[slot];
    unsigned nf = w.blockFrictionHeaders[slot].numFrictionConstr[0];
    return h.numNormalConstr[0] <= 6 && nf <= 4 && !(nf & 1) && h.restitutionXdt[0] >= 0.f;
}
DEV bool treeLink(Inputs in, unsigned j, unsigned n) {
    auto& a = *in.a;
    auto* tree = a.mArticulationLinkBlocks;
    auto& link = tree[j];
    unsigned p = link.mParents[0], start = link.mChildrenOffset[0], nc = link.mNumChildren[0];
    if (link.mNbStaticJoints[0] || link.mDofs[0] > 1 || (j && p >= j) ||
        (nc && (start <= j || nc > n || start > n - nc)) ||
        (!j && (p || link.mDofs[0] || link.mNbStaticContacts[0])))
        return false;
    if (!loadSpatialVector(link.mScratchImpulse, 0).top.isZero() ||
        !loadSpatialVector(link.mScratchImpulse, 0).bottom.isZero())
        return false;
    for (unsigned k = 0; k < nc; ++k)
        if (tree[start + k].mParents[0] != j) return false;
    if (j && (j < tree[p].mChildrenOffset[0] || j - tree[p].mChildrenOffset[0] >= tree[p].mNumChildren[0]))
        return false;
    auto* paths = a.mPathToRootBitFieldBlocks;
    if (paths[j].bitField[0] != ((j ? paths[p].bitField[0] : 0ull) | (1ull << j))) return false;
    if (link.mDofs[0]) {
        unsigned ix = link.mJointOffset[0];
        if (ix >= a.mArticulationBlocks->mTotalDofs[0]) return false;
        if (link.mJointType[0] != PxArticulationJointType::eREVOLUTE_UNWRAPPED &&
            link.mJointType[0] != PxArticulationJointType::ePRISMATIC)
            return false;
        auto& q = a.mArticulationDofBlocks[ix];
        auto& c = q.mConstraintData;
        if (q.mMotion[0] != PxArticulationMotion::eLIMITED || c.mMaxEffort[0] > 0.f ||
            c.mStaticFrictionEffort[0] != 0.f || c.mViscousFrictionCoefficient[0] != 0.f ||
            c.mMaxDeprecatedFrictionForce[0] != 0.f || c.mAccumulatedFrictionImpulse[0] != 0.f ||
            q.mDeferredQstZ[0] != 0.f)
            return false;
    }
    if (link.mNbStaticContacts[0] > FixedTree::maxStatic) return false;
    for (unsigned k = 0; k < link.mNbStaticContacts[0]; ++k) {
        auto& w = in.s->iterativeData;
        auto& b = w.blockConstraintBatch[link.mStaticContactStartIndex[0] + k];
        if (!treeContact(w, b) || b.bodyANodeIndex[0].isArticulation() == b.bodyBNodeIndex[0].isArticulation())
            return false;
    }
    return true;
}
// The review kernel always uses 512 threads. Scan the packed contact
// counts by warp, then scan the 16 warp totals. A bad width forces the
// result over capacity before any velocity addresses are decoded.
DEV void pairOffsets(unsigned* offsets, unsigned batches, unsigned width) {
    static_assert(maxPairs <= 512 && FixedTree::maxPatches <= 512);
    unsigned t = threadIdx.x;
    __shared__ unsigned baseOffset[16];
    unsigned lane = t % 32, row = t / 32;
    unsigned prefix = t >= batches ? 0 : (width && width <= 32 ? width : maxPairs + 1);
    for (int k = 1; k < 32; k *= 2) {
        unsigned inc = __shfl_up_sync(FULL_MASK, prefix, k);
        if (lane >= k) prefix += inc;
    }
    if (lane == 31) baseOffset[row] = prefix;
    __syncthreads();
    if (!row) {
        unsigned sum = lane < 16 ? baseOffset[lane] : 0;
        for (int k = 1; k < 16; k *= 2) {
            unsigned inc = __shfl_up_sync(FULL_MASK, sum, k);
            if (lane >= k) sum += inc;
        }
        if (lane < 16) baseOffset[lane] = sum;
    }
    __syncthreads();
    if (!t) offsets[0] = 0;
    if (t < batches) offsets[t + 1] = prefix + (row ? baseOffset[row - 1] : 0);
    __syncthreads();
}

extern "C" __global__ void inspectTree(Inputs in, unsigned* plan, TreeStorage* memory, unsigned propagations) {
    auto& a = *in.a;
    auto& d = *in.d;
    unsigned t = threadIdx.x;
    if (blockDim.x != 512 || d.numIslands != 1 || d.numSolverBodies > maxBodies || d.numBatches > maxPairs ||
        d.numArticBatches > FixedTree::maxPatches || a.nbArticulations != 1 ||
        !a.isExternalForcesEveryTgsIterationEnabled || a.mMaxLinksPerArticulation > treeSize || !d.numSlabs ||
        d.numSlabs > maxSlabs || a.nbSlabs != d.numSlabs || unsigned(in.loops) > maxParts ||
        bool(in.loops) != bool(d.numArticBatches || d.numBatches)) {
        if (!t) *plan = 1;
        return;
    }
    auto& island = d.islandContextPool[0];
    unsigned first = island.mBodyStartIndex, count = island.mBodyCount, total = d.numSolverBodies;
    const auto& body = a.mArticulationBlocks[0];
    unsigned n = body.mNumLinks[0], dofs = body.mTotalDofs[0];
    if (!first || first >= total || total - first != count || island.mNumPartitions != in.loops ||
        island.mBatchCount != d.numBatches || island.mNumPositionIterations < 3 ||
        island.mNumVelocityIterations != 1 || island.mArticulationCount != 1 || island.mBatchStartIndex ||
        island.mArtiBatchStartIndex || island.mStartPartitionIndex || island.mSelfArtiBatchCount ||
        body.mTotalSelfConstraintCount || n < 2 || n > a.mMaxLinksPerArticulation ||
        dofs > a.mMaxDofsPerArticulation || !(body.mFlags[0] & PxArticulationFlag::eFIX_BASE) ||
        body.mStateDirty[0] || body.mNumFixedTendons[0] || body.mNumSpatialTendons[0] ||
        body.mNumMimicJoints[0] > treeSize) {
        if (!t) *plan = 2;
        return;
    }
    __shared__ unsigned bad, statics, active, onTable;
    __shared__ unsigned predecessor[maxRows], outputSlots[maxBodies * maxSlabs];
    __shared__ unsigned long long seen[maxParts];
    if (!t) bad = statics = active = onTable = 0;
    if (t < maxParts) seen[t] = 0;
    for (unsigned k = t; k < maxRows; k += blockDim.x) predecessor[k] = 0;
    for (unsigned k = t; k < maxBodies * maxSlabs; k += blockDim.x) outputSlots[k] = 0;
    __syncthreads();
    auto& w = in.s->iterativeData;
    if (t < 32) {
        bool moving = t < n && a.mArticulationLinkBlocks[t].mDofs[0];
        auto mask = __ballot_sync(FULL_MASK, moving);
        if (__popc(mask) != dofs ||
            (moving && __popc(mask & ((1u << t) - 1)) != a.mArticulationLinkBlocks[t].mJointOffset[0]))
            atomicOr(&bad, 4u);
        if (t < n) {
            if (!treeLink(in, t, n)) atomicOr(&bad, 8u);
            atomicAdd(&statics, unsigned(a.mArticulationLinkBlocks[t].mNbStaticContacts[0]));
        }
        if (t < body.mNumMimicJoints[0]) {
            auto& c = a.mArticulationMimicJointBlocks[t];
            unsigned x = c.mLinkA[0], y = c.mLinkB[0];
            if (!x || !y || x >= n || y >= n || x == y || !(mask & (1u << x)) || !(mask & (1u << y)) ||
                c.mInternalData.mDofA[0] || c.mInternalData.mDofB[0])
                atomicOr(&bad, 16u);
        }
    }
    if (t < count) {
        if (d.mRigidStaticContactCounts[t]) atomicOr(&onTable, 1u << (first + t));
        auto& b = d.mBodySimBufferDeviceData[d.solverBodyDataPool[first + t].islandNodeIndex.index()];
        float4 l = b.externalLinearAcceleration, r = b.externalAngularAcceleration;
        if (b.lockFlags || l.x || l.y || l.z || r.x || r.y || r.z || d.mRigidStaticJointCounts[t] ||
            d.mRigidStaticContactCounts[t] > maxWall)
            atomicOr(&bad, 32u);
    }
    for (unsigned tid = t; tid < count * maxWall; tid += blockDim.x) {
        unsigned id = tid / maxWall, k = tid % maxWall;
        if (k < d.mRigidStaticContactCounts[id]) {
            auto& b = w.blockConstraintBatch[d.mRigidStaticContactStartIndices[id] + k];
            if (!supportedPatch(w, b, __popc(b.mask & ((1u << id) - 1)))) atomicOr(&bad, 64u);
        }
    }
    // There is one rigid endpoint per arm patch and two per rigid pair.
    // Each chain starts in the solver body reference table, may traverse
    // several partitions and terminates in exactly one averaging slot.
    unsigned na = d.numArticBatches, nr = d.numBatches, ns = d.numSlabs;
    __shared__ unsigned offsets[maxPairs + 1], armParts;
    if (!t) armParts = 0;
    pairOffsets(offsets, nr, t < nr ? w.blockConstraintBatch[t].mDescStride : 0);
    unsigned numPairs = offsets[nr];
    if (!t) memory->numPairs = numPairs;
    if (numPairs > maxPairs || 2 * numPairs + na > maxRows) {
        if (!t) *plan = bad | 128u;
        return;
    }
    if (t < in.loops) {
        unsigned begin = t && nr ? d.constraintsPerPartition[t - 1] : 0;
        unsigned end = nr ? d.constraintsPerPartition[t] : 0;
        if (end < begin || end > nr || (t + 1 == in.loops && end != nr))
            atomicOr(&bad, 128u);
        else
            memory->pairEnd[t] = offsets[end];
        unsigned lo = t && na ? d.artiConstraintsPerPartition[t - 1] : 0;
        unsigned hi = na ? d.artiConstraintsPerPartition[t] : 0;
        if (hi < lo || hi - lo > ns || hi > na || (t + 1 == in.loops && hi != na)) atomicOr(&bad, 128u);
        if (hi > lo) {
            atomicMax(&armParts, t + 1);
            unsigned hold = a.mImpulseHoldingLink[t];
            auto bits = a.mPathToRootsPerPartition[t].bitField[0];
            if (!(a.mPartitionAverageScale[t] > 0.f) || (t && (hold >= n || bits >> n))) atomicOr(&bad, 128u);
        } else if (hi != na)
            atomicOr(&bad, 128u);
    }
    __syncthreads();
    if (!t) memory->armParts = armParts;
    if (propagations != (in.loops ? max(1u, armParts) : 0u)) {
        if (!t) *plan = 65536u;
        return;
    }
    // Decode a PhysX velocity address (three float4 rows, 32 lanes).
    // Every edge must advance to a later partition of the same body.
    // An initial reference has no preceding partition.
    auto send = [&](unsigned slot, unsigned r, unsigned p) -> unsigned {
        unsigned stride = (nr + na) * 192;
        if (slot >= stride) {
            unsigned out = slot - stride;
            unsigned index = (out / 96) * 32 + out % 32;
            if (p == ~0u || out % 96 >= 32 || index / ns != r - first || atomicAdd(outputSlots + index, 1u))
                atomicOr(&bad, 2048u);
            return maxRows + index % ns;
        }
        unsigned ix = slot / 192;
        unsigned side = (slot % 192) / 96, lane = slot % 96;
        auto& b = w.blockConstraintBatch[ix];
        if (lane >= b.mDescStride || lane >= 32 ||
            (side ? b.bodyBNodeIndex[lane] : b.bodyANodeIndex[lane]).isArticulation() ||
            (side ? b.bodyBIndex[lane] : b.bodyAIndex[lane]) != r ||
            (p != ~0u && ix < (ix < nr ? d.constraintsPerPartition[p] : nr + d.artiConstraintsPerPartition[p]))) {
            atomicOr(&bad, 1024u);
            return 0;
        }
        unsigned dest = ix < nr ? na + 2 * (offsets[ix] + lane) + side : ix - nr;
        if (dest >= na + 2 * numPairs || atomicAdd(predecessor + dest, 1u)) atomicOr(&bad, 4096u);
        return dest;
    };
    if (t < nr) {
        auto& b = w.blockConstraintBatch[t];
        unsigned p = 0;
        while (p < in.loops && t >= d.constraintsPerPartition[p]) ++p;
        for (unsigned lane = 0; lane < b.mDescStride; ++lane) {
            unsigned x = b.bodyAIndex[lane], y = b.bodyBIndex[lane], slab = b.slabId[lane];
            if (p == in.loops || x < first || x >= total || y < first || y >= total || x == y || slab >= ns ||
                b.bodyANodeIndex[lane].isArticulation() || b.bodyBNodeIndex[lane].isArticulation() ||
                !supportedPatch(w, b, lane)) {
                atomicOr(&bad, 256u);
                continue;
            }
            atomicOr(&active, (1u << x) | (1u << y));
            auto& row = memory->rows[offsets[t] + lane];
            row.left = x;
            row.right = y;
            row.slab = slab;
            row.slot = lane;
            row.batch = t;
            row.destA = send(b.remappedBodyAIndex[lane], x, p);
            row.destB = send(b.remappedBodyBIndex[lane], y, p);
        }
    }
    if (t < na) {
        auto& b = w.blockConstraintBatch[nr + t];
        unsigned p = 0;
        while (p < in.loops && t >= d.artiConstraintsPerPartition[p]) ++p;
        bool front = b.bodyANodeIndex[0].isArticulation();
        unsigned r = front ? b.bodyBIndex[0] : b.bodyAIndex[0];
        unsigned link = (front ? b.bodyANodeIndex[0] : b.bodyBNodeIndex[0]).articulationLinkId();
        unsigned slab = b.slabId[0];
        if (p == in.loops || b.mDescStride != 1 || !treeContact(w, b) || slab >= ns || r < first || r >= total ||
            front == b.bodyBNodeIndex[0].isArticulation() || link >= n ||
            (front ? b.bodyAIndex[0] : b.bodyBIndex[0])) {
            atomicOr(&bad, 256u);
        } else {
            atomicOr(&active, 1u << r);
            auto mask = a.slabDirtyMasks[p * ns + slab];
            unsigned src = (nr + t) * 192 + (front ? 0 : 96);
            if ((atomicOr(&seen[p], 1ull << slab) & (1ull << slab)) ||
                !((mask.x == link && mask.y == src && mask.z == ~0u) ||
                  (mask.z == link && mask.w == src && mask.x == ~0u)))
                atomicOr(&bad, 512u);
            unsigned slot = front ? b.remappedBodyBIndex[0] : b.remappedBodyAIndex[0];
            memory->dest[t] = send(slot, r, p);
        }
    }
    __syncthreads();
    for (unsigned i = t; (na + nr) && i < count * ns; i += blockDim.x) {
        unsigned ref = d.solverBodyReferences[i].mRemappedBodyIndex;
        if (outputSlots[i] != (ref != ~0u)) atomicOr(&bad, 16384u);
        if (ref != ~0u) send(ref, first + i / ns, ~0u);
    }
    __syncthreads();
    for (unsigned i = t; i < na + 2 * numPairs; i += blockDim.x)
        if (predecessor[i] != 1) atomicOr(&bad, 8192u);
    __syncthreads();
    if (!t) {
        *plan = bad | (statics > FixedTree::maxStatic ? 32768u : 0u);
        plan[3] = island.mNumPositionIterations - 2;
        plan[1] = total;
        // Fall back to a separate solveWalls pass when the static contacts
        // of active bodies exceed the device buffer.
        unsigned local = 0;
        for (unsigned field = active & onTable; field; field &= field - 1)
            local += d.mRigidStaticContactCounts[__ffs(field) - 1 - first];
        plan[2] = local > TreeStorage::wallCapacity ? ~0u : active;
        memory->wallCount = local > TreeStorage::wallCapacity ? 0 : local;
    }
}

extern "C" __global__ void solveTree(Inputs in, float elapsed, unsigned active, unsigned repeats,
                                     TreeStorage* memory) {
    extern __shared__ __align__(16) char fixedScratch[];
    // Each other block handles one independent body. When the contact
    // graph has more static rows than fit here the host launches only
    // block zero, then launches solveWalls for every rigid body.
    if (blockIdx.x) {
        unsigned id = blockIdx.x;
        if (id >= in.d->islandContextPool[0].mBodyStartIndex && !(active & (1u << id))) {
            in.loops = 0;
            reinterpret_cast<Wall*>(fixedScratch)->step(in, id, elapsed, repeats);
        }
        return;
    }
    auto& m = *reinterpret_cast<Branch*>(fixedScratch);
    if (threadIdx.x >= 32) {
        if (in.loops) m.pairSolve(in, threadIdx.x - 32, memory, elapsed, repeats, active);
        return;
    }
    unsigned j = threadIdx.x;
    float dt = in.s->stepDt;
    if (!j) {
        m.memory = memory;
        m.reserve(memory->fixedRows, memory->wallCount);
        m.armParts = memory->armParts;
    }
    __syncwarp();
    m.load(*in.a, dt);
    m.loadContacts(in);
    if (active && active != ~0u) m.indexLocal(in, j, active);
    __syncwarp();
    if (in.loops && !in.d->numArticBatches) m.meet();
    if (!j) m.gravity(in);
    __syncwarp();
    for (unsigned k = 0; k < repeats; ++k) {
        m.prepare(j);
        if (j < m.n && m.joint[j] != ~0u) m.st[j] += m.d[j].extvel;
        __syncwarp();
        if (in.loops) m.interact(in, j, elapsed, active, k == 0, k + 1 == repeats);
        if (!j) {
            m.mimic(in.bias, dt, in.invDt);
            m.internal(elapsed, in.bias, dt, in.invDt);
            m.flush();
        }
        __syncwarp();
        m.integrate(j, dt);
        __syncwarp();
        elapsed += dt;
    }
    // With a fixed base, no static joints and no self constraints, no
    // intermediate iteration reads link poses. PhysX rebuilds those from
    // the final joint positions in its original last position iteration.
    m.store(*in.a);
    if (!j && m.armParts > 1) in.a->mArticulationBlocks[0].mLinkWithDeferredImpulse[0] = m.hold[m.armParts - 1];
    if (j < m.n) {
        auto& w = in.s->iterativeData;
        for (unsigned k = 0; k < m.contacts[j]; ++k) {
            auto ix = m.offset[j] + k;
            m.contactRow(ix).flush(w, w.blockConstraintBatch[m.batch[ix]], 0);
        }
    }
}
extern "C" __global__ void solveWalls(Inputs in, float elapsed) {
    unsigned id = blockIdx.x + 1;
    if (id < in.d->islandContextPool[0].mBodyStartIndex) return;
    extern __shared__ __align__(16) char fixedScratch[];
    reinterpret_cast<Wall*>(fixedScratch)->step(in, id, elapsed);
}
