// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// The solver carries split impulses through the closest shared ancestor
// between adjacent partitions. The last partition propagates to the root.
constexpr unsigned maxParts = 16, maxSlabs = 64, maxBodies = 32;
// Warp zero advances the tree. Seven other warps each hold 32 rigid
// patches across iterations. A second bank uses device memory on demand.
constexpr unsigned pairLanes = 7 * 32, maxPairs = 2 * pairLanes;
constexpr unsigned maxRows = 896;
struct PairLane {
    unsigned char left, right, slab, slot;
    unsigned short batch, destA, destB;
};
struct TreeStorage {
    static constexpr unsigned wallCapacity = 264;
    Rigid walls[wallCapacity];
    Surface surfaces[wallCapacity];
    Grasp fixedRows[FixedTree::maxStatic];
    Grasp extra[FixedTree::maxPatches];
    Rigid spill[pairLanes];
    PairLane rows[maxPairs];
    unsigned short dest[FixedTree::maxPatches];
    unsigned pairEnd[maxParts];
    unsigned numPairs, armParts, wallCount;
};
static_assert(sizeof(TreeStorage) <= (1024u << 10));

struct Branch : FixedTree {
    // Static and moving contacts grow into opposite ends of shared memory.
    // Larger manifolds retain the remaining rows in a separate device buffer.
    TreeStorage* memory;
    DEV Grasp& moving(unsigned i) { return i + staticCount < cached ? patch(cached - 1 - i) : memory->extra[i]; }
    State body[maxBodies];
    unsigned long long mask[maxBodies + 1];
    unsigned end[maxParts], hold[maxParts], bits[maxParts];
    unsigned char parentLink[maxPatches], object[maxPatches], slab[maxPatches];
    unsigned short next[maxPatches];
    bool left[maxPatches];
    Velocity carried[maxRows];
    unsigned short outputSlot[maxBodies][maxSlabs];
    // Each active body owns an ordered range. Unsupported rows keep
    // their original representation throughout all iterations.
    bool compact[maxBodies];
    DEV Surface& fixedPatch(unsigned i) {
        auto* local = reinterpret_cast<Surface*>(storage + cached * sizeof(Grasp));
        return i < localSize ? local[i] : memory->surfaces[i];
    }
    unsigned firstLocal[maxBodies];
    unsigned armParts;
    // Reserve consecutive ranges for static patches on each active body.
    DEV void indexLocal(Inputs in, unsigned j, unsigned active) {
        unsigned first = in.d->islandContextPool[0].mBodyStartIndex;
        unsigned count = 0;
        if (j >= first && j < in.d->numSolverBodies && (active & (1u << j)))
            count = in.d->mRigidStaticContactCounts[j - first];
        unsigned prefix = count;
        for (unsigned delta = 1; delta < 32; delta *= 2) {
            unsigned inc = __shfl_up_sync(FULL_MASK, prefix, delta);
            if (j >= delta) prefix += inc;
        }
        firstLocal[j] = prefix - count;
        __syncwarp();
    }
    // One warp per body. As in solveWalls, each lane processes a chain
    // of 16 or fewer contacts. Sum the slab results in ascending order.
    DEV void wallPatches(Inputs in, unsigned id, unsigned lane, float elapsed, bool save, bool load) {
        unsigned first = in.d->islandContextPool[0].mBodyStartIndex;
        unsigned r = id - first;
        unsigned count = in.d->mRigidStaticContactCounts[r];
        if (!count) return;
        auto& w = in.s->iterativeData;
        unsigned start = in.d->mRigidStaticContactStartIndices[r];
        unsigned begin = firstLocal[id];
        if (load) {
            bool ok = true;
            for (unsigned k = lane; k < count; k += 32) {
                auto& b = w.blockConstraintBatch[start + k];
                auto& p = memory->walls[begin + k];
                p.load(w, b, __popc(b.mask & ((1u << r) - 1)));
                auto& f = fixedPatch(begin + k);
                if (Surface::accepts(p))
                    f.init(p);
                else
                    ok = false;
            }
            bool allow = __all_sync(FULL_MASK, ok);
            if (!lane) compact[id] = allow;
        }
        __syncwarp();
        State z = body[id];
        State other{{Vec(0.f), Vec(0.f)}, Vec(0.f), Vec(0.f)};
        if (compact[id]) {
            for (unsigned k = lane * 16; k < min(count, lane * 16 + 16); ++k) fixedPatch(begin + k).step(z);
        } else {
            for (unsigned k = lane * 16; k < min(count, lane * 16 + 16); ++k)
                memory->walls[begin + k].step(z, other, 1.f, 1.f, elapsed);
        }
        unsigned size = (count + 15) / 16;
        State total = z;
        for (int k = 1; k < size; ++k) {
            total.v.x += __shfl_sync(FULL_MASK, z.v.x, k);
            total.v.y += __shfl_sync(FULL_MASK, z.v.y, k);
            total.v.z += __shfl_sync(FULL_MASK, z.v.z, k);
            total.w.x += __shfl_sync(FULL_MASK, z.w.x, k);
            total.w.y += __shfl_sync(FULL_MASK, z.w.y, k);
            total.w.z += __shfl_sync(FULL_MASK, z.w.z, k);
            total.x.x += __shfl_sync(FULL_MASK, z.x.x, k);
            total.x.y += __shfl_sync(FULL_MASK, z.x.y, k);
        }
        __syncwarp();
        if (!lane) {
            float scale = 1.f / float(size);
            total.v *= scale;
            total.w *= scale;
            total.x.x *= scale;
            total.x.y *= scale;
            body[id] = total;
        }
        if (save) {
            __syncwarp();
            for (unsigned k = lane; k < count; k += 32) {
                auto& b = w.blockConstraintBatch[start + k];
                if (compact[id]) fixedPatch(begin + k).save(memory->walls[begin + k]);
                memory->walls[begin + k].flush(w, b, __popc(b.mask & ((1u << r) - 1)));
            }
        }
    }

    // IDs below maxRows refer to a later input. Higher IDs indicate a
    // final output, stored at this endpoint until the average is taken.
    DEV void forward(unsigned r, unsigned id, unsigned dest, Velocity v) {
        if (dest < maxRows)
            carried[dest] = v;
        else {
            outputSlot[r][dest - maxRows] = id;
            carried[id] = v;
        }
    }

    DEV void prepareBodies(Inputs in, unsigned j, unsigned affectedBodies, bool load) {
        auto& w = in.s->iterativeData;
        unsigned nBodies = in.d->numSolverBodies, first = in.d->islandContextPool[0].mBodyStartIndex;
        if (j >= first && j < nBodies && (affectedBodies & (1u << j))) {
            auto& info = in.d->solverBodyDataPool[j];
            auto& bs = in.d->mBodySimBufferDeviceData[info.islandNodeIndex.index()];
            auto* pool = w.solverBodyVelPool + in.d->accumulatedBodyDeltaVOffset;
            if (load) body[j].read(pool + j, nBodies);
            if (!bs.disableGravity) body[j].v += (in.g * in.s->stepDt) * bs.sleepAngVelAccXYZ_accelScaleW.w;
        }
        mask[j] = 0;
        if (!j) mask[maxBodies] = 0;
        __syncwarp();
    }
    // Barrier 2 includes the arm. Barrier 3 is only for the seven
    // rigid-body warps after the last partition that shares an arm
    // contact, or throughout a solve with no such contacts.
    DEV void meet(bool alone = false) {
        static_assert(pairLanes + 32 == 256);
        if (alone)
            asm volatile("bar.sync 3, 224;" ::: "memory");
        else
            asm volatile("bar.sync 2, 256;" ::: "memory");
    }
    // Preserve PhysX's per-lane addition order when there are more
    // slabs than lanes, then use its XOR reduction before integration.
    DEV void average(Inputs in, unsigned j, unsigned warp, unsigned affectedBodies, float elapsed, bool save,
                     bool load) {
        unsigned ns = in.d->numSlabs;
        auto& island = in.d->islandContextPool[0];
        for (unsigned r = island.mBodyStartIndex + warp; r < in.d->numSolverBodies; r += pairLanes / 32) {
            if (!(affectedBodies & (1u << r))) continue;
            Velocity z{Vec(0.f), Vec(0.f)};
            for (unsigned s = j; s < ns; s += 32)
                if (in.d->solverBodyReferences[(r - island.mBodyStartIndex) * ns + s].mRemappedBodyIndex != ~0u)
                    z += carried[outputSlot[r][s]] - body[r];
            for (unsigned k = 16; k; k >>= 1) z.reduce(k);
            if (!j) {
                float scale = 1.f / float(max(1, __popcll(mask[r])));
                body[r] += z * scale;
            }
            if (affectedBodies != ~0u) wallPatches(in, r, j, elapsed, save, load);
            if (j) continue;
            auto& w = in.s->iterativeData;
            if (affectedBodies != ~0u) {
                auto& tx = in.d->solverBodyTxIDataPool[r];
                body[r].advance(tx, in.s->stepDt);
                if (save) {
                    auto* refs = in.d->solverBodyReferences + (r - island.mBodyStartIndex) * ns;
                    for (unsigned i = 0; i < ns; ++i)
                        if (refs[i].mRemappedBodyIndex != ~0u)
                            body[r].write(w.solverBodyVelPool + refs[i].mRemappedBodyIndex, 32);
                }
            }
            if (save)
                body[r].write(w.solverBodyVelPool + in.d->accumulatedBodyDeltaVOffset + r, in.d->numSolverBodies);
        }
    }
    DEV unsigned loadPair(IterativeSolveDataTGS& w, TreeStorage* plan, unsigned i, PairLane& row, Rigid& patch) {
        row = plan->rows[i];
        patch.load(w, w.blockConstraintBatch[row.batch], row.slot);
        unsigned p = 0;
        while (i >= plan->pairEnd[p]) ++p;
        return p;
    }
    DEV void markPair(const PairLane& row, const Rigid& patch, unsigned id, float elapsed) {
        unsigned a = row.left, b = row.right;
        if (patch.active(body[a], body[b], elapsed)) {
            atomicOr(mask + a, 1ull << row.slab);
            atomicOr(mask + b, 1ull << row.slab);
        }
        carried[id] = body[a];
        carried[id + 1] = body[b];
    }
    DEV void solvePair(const PairLane& row, Rigid& patch, unsigned id, float elapsed) {
        unsigned a = row.left, b = row.right;
        State va{carried[id], body[a].x, body[a].r};
        State vb{carried[id + 1], body[b].x, body[b].r};
        float ra = max(1, __popcll(mask[a])), rb = max(1, __popcll(mask[b]));
        patch.step(va, vb, ra, rb, elapsed);
        forward(a, id, row.destA, va);
        forward(b, id + 1, row.destB, vb);
    }
    __device__ __noinline__ void pairSolve(Inputs in, unsigned j, TreeStorage* plan, float elapsed,
                                           unsigned repeats, unsigned active) {
        auto& w = in.s->iterativeData;
        PairLane row{}, second{};
        Rigid patch;
        Rigid& extra = plan->spill[j];
        unsigned p = j < plan->numPairs ? loadPair(w, plan, j, row, patch) : ~0u;
        unsigned q = j + pairLanes < plan->numPairs ? loadPair(w, plan, j + pairLanes, second, extra) : ~0u;
        unsigned id = in.d->numArticBatches + 2 * j;
        unsigned nextId = id + 2 * pairLanes;
        // If the arm is independent, wait just once for the initial
        // offsets and cache partition. The first rigid warp can then
        // apply gravity while the arm solves its internal constraints.
        bool alone = !in.d->numArticBatches;
        if (alone) meet();
        for (unsigned z = 0; z < repeats; ++z) {
            if (alone && j < 32) prepareBodies(in, j, active, !z);
            meet(alone);
            if (p != ~0u) markPair(row, patch, id, elapsed);
            if (q != ~0u) markPair(second, extra, nextId, elapsed);
            meet(alone);
            for (unsigned k = 0; k < in.loops; ++k) {
                if (p == k) solvePair(row, patch, id, elapsed);
                if (q == k) solvePair(second, extra, nextId, elapsed);
                meet(k >= plan->armParts);
            }
            average(in, j & 31, j / 32, active, elapsed, z + 1 == repeats, !z);
            // The tree can solve internal joints concurrently. It must
            // wait for rigid bodies before applying gravity again.
            if (z + 1 < repeats) meet(alone);
            elapsed += in.s->stepDt;
        }
        if (p != ~0u) patch.flush(w, w.blockConstraintBatch[row.batch], row.slot);
        if (q != ~0u) extra.flush(w, w.blockConstraintBatch[second.batch], second.slot);
    }
    V impulses[maxSlabs], base;
    unsigned affected[maxSlabs];
    DEV void markActive(Inputs in, unsigned j, unsigned batches, unsigned affectedBodies, bool load) {
        if (j < n) l[j].imp = V::Zero();
        auto& w = in.s->iterativeData;

        if (load && j < armParts) {
            end[j] = in.d->artiConstraintsPerPartition[j];
            hold[j] = in.a->mImpulseHoldingLink[j];
            bits[j] = unsigned(in.a->mPathToRootsPerPartition[j].bitField[0]);
        }
        prepareBodies(in, j, affectedBodies, load);
        meet();
        for (unsigned i = j; i < batches; i += 32) {
            auto& t = moving(i);
            if (load) {
                auto& b = w.blockConstraintBatch[in.d->numBatches + i];
                bool a = b.bodyANodeIndex[0].isArticulation();
                unsigned r = a ? b.bodyBIndex[0] : b.bodyAIndex[0];
                unsigned l = (a ? b.bodyANodeIndex[0] : b.bodyBNodeIndex[0]).articulationLinkId();
                left[i] = a;
                parentLink[i] = l;
                object[i] = r;
                slab[i] = b.slabId[0];
                next[i] = memory->dest[i];
                t.load(w, b, 0);
            }
            unsigned l = parentLink[i], r = object[i];
            bool a = left[i];
            State x;
            if (i < end[0]) {
                x.w = this->l[l].v.top;
                x.v = this->l[l].v.bottom;
                x.r = this->l[l].dm.top;
                x.x = this->l[l].dm.bottom;
            } else
                // The SDK marks active slabs immediately after preparing
                // partition zero. Later slots still hold the last iteration.
                x.read(w.solverBodyVelPool + (in.d->numBatches + i) * 192 + (a ? 0 : 96), 32);
            auto& z = body[r];
            V av(x.w, x.v), ad(x.r, x.x), rv(z.w, z.v), rd(z.r, z.x);
            if (t.active(a ? av : rv, a ? rv : av, a ? ad : rd, a ? rd : ad, elapsed_)) {
                atomicOr(mask + r, 1ull << slab[i]);
                atomicOr(mask + maxBodies, 1ull << slab[i]);
            }
            carried[i] = z;
        }
        __syncwarp();
    }
    float elapsed_;
    DEV V descend(unsigned chain, V v) {
        while (chain) {
            unsigned j = __ffs(chain) - 1;
            auto& q = d[j];
            v = translate(-l[j].rw, v);
            if (joint[j] != ~0u) {
                float u = q.inv * (st[j] - q.Is.innerProduct(v));
                v += q.motion * u;
            }
            chain &= chain - 1;
        }
        return v;
    }
    // Propagate just one link. The caller enumerates the union of
    // paths in descending link order down to the common ancestor.
    DEV void transmit(unsigned j) {
        auto& b = l[j];
        V z = b.imp;
        b.si += z;
        b.imp = V::Zero();
        if (joint[j] != ~0u) {
            auto& q = d[j];
            float f = 0.f - q.motion.innerProduct(z);
            st[j] += f;
            z += q.IsInvD * f;
        }
        l[parent[j]].imp += translate(b.rw, z);
    }
    // One lane per contact. The solver remaps a rigid result either to
    // a later partition's input or to its final average slot. Neither
    // mapping is guaranteed to follow the original slab order.
    DEV void partition(Inputs in, unsigned j, unsigned p, unsigned slabs, bool save) {
        unsigned lo = p ? end[p - 1] : 0;
        unsigned i = lo + j;
        for (unsigned s = j; s < slabs; s += 32) affected[s] = ~0u;
        __syncwarp();
        unsigned ac = max(1, __popcll(mask[maxBodies]));
        for (; i < end[p]; i += 32) {
            unsigned k = parentLink[i], r = object[i];
            bool a = left[i];
            auto& b = l[k];
            V av = b.v;
            if (p) av += descend(path[k] & ~path[hold[p]], base);
            V ad = b.dm, rv(carried[i].w, carried[i].v), rd(body[r].r, body[r].x);
            {
                State x;
                x.v = av.bottom;
                x.w = av.top;
                x.x = ad.bottom;
                x.r = ad.top;
                x.write(in.s->iterativeData.solverBodyVelPool + (in.d->numBatches + i) * 192 + (a ? 0 : 96), 32);
            }
            V x = a ? av : rv, y = a ? rv : av, ia = V::Zero(), ib = V::Zero();
            unsigned rc = max(1, __popcll(mask[r]));
            auto& t = moving(i);
            t.step(x, y, a ? ad : rd, a ? rd : ad, elapsed_, ia, ib, a ? ac : rc, a ? rc : ac);
            unsigned s = slab[i];
            affected[s] = k;
            impulses[s] = a ? ia : ib;
            V v = a ? y : x;
            unsigned dest = next[i];
            Velocity z{v.bottom, v.top};
            forward(r, i, dest, z);
            if (save)
                t.flush(in.s->iterativeData, in.s->iterativeData.blockConstraintBatch[in.d->numBatches + i], 0);
        }
        __syncwarp();
        // Each lane sums a different link. Keep the original slab
        // order within each sum and finish all links before propagation.
        if (j < n) {
            float scale = 1.f / float(ac);
            V impulse = l[j].imp;
            for (unsigned s = 0; s < slabs; ++s)
                if (affected[s] == j) impulse += impulses[s] * scale;
            l[j].imp = impulse;
        }
        __syncwarp();
        if (!j) {
            if (p + 1 < armParts) {
                unsigned next = p + 1, common = hold[next];
                unsigned field = bits[next];
                while (field) {
                    unsigned q = 31 - __clz(field);
                    if (q == common) break;
                    transmit(q);
                    field ^= 1u << q;
                }
                base = response[common] * (-l[common].imp);
            } else {
                for (unsigned q = n - 1; q; --q) transmit(q);
                root = l[0].imp + root;
                l[0].imp = V::Zero();
            }
        }
        __syncwarp();
    }
    DEV void interact(Inputs in, unsigned j, float elapsed, unsigned affectedBodies, bool load, bool save) {
        if (!j) {
            elapsed_ = elapsed;
            flush();
        }
        __syncwarp();
        if (j && j < n) {
            auto& b = l[j];
            b.v += b.scratch;
            b.sv += b.scratch;
            b.cf += b.scratch;
            if (joint[j] != ~0u) d[j].dq += speed[j];
        }
        __syncwarp();
        if (!armParts) {
            if (j < n) l[j].imp = V::Zero();
            __syncwarp();
            return;
        }
        unsigned ns = in.d->numSlabs;
        if (!load) meet();
        markActive(in, j, in.d->numArticBatches, affectedBodies, load);
        meet();
        for (unsigned p = 0; p < armParts; ++p) {
            partition(in, j, p, ns, save);
            meet();
        }
        __syncwarp();
    }
};
static_assert(sizeof(Branch) <= 100352);
