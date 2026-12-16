// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// The solver carries split impulses through the closest shared ancestor
// between adjacent partitions. The last partition propagates to the root.
constexpr unsigned maxParts = 16, maxSlabs = 32, maxBodies = 32;
// Warp zero advances the tree. The remaining six warps keep one rigid
// contact patch per lane, in registers across all position iterations.
constexpr unsigned maxPairs = 192;
constexpr unsigned maxRows = 512;
struct PairLane {
    unsigned char left, right, slab, slot;
    unsigned short batch, destA, destB;
};
struct TreeStorage {
    Grasp extra[FixedTree::maxPatches];
    PairLane rows[maxPairs];
    unsigned short dest[FixedTree::maxPatches];
    unsigned pairEnd[maxParts];
    unsigned numPairs, armParts;
};
static_assert(sizeof(TreeStorage) <= (512u << 10));

struct Branch : FixedTree {
    // Static and moving contacts grow into opposite ends of shared memory.
    // Larger manifolds retain the remaining rows in a separate device buffer.
    TreeStorage* memory;
    DEV Grasp& moving(unsigned i) { return i + staticCount < cached ? patch[cached - 1 - i] : memory->extra[i]; }
    State body[maxBodies];
    unsigned mask[maxBodies + 1];
    unsigned end[maxParts], hold[maxParts], bits[maxParts];
    unsigned char parentLink[maxPatches], object[maxPatches], slab[maxPatches];
    unsigned short next[maxPatches];
    bool left[maxPatches];
    Velocity carried[maxRows];
    unsigned short outputSlot[maxBodies][maxSlabs];
    static constexpr unsigned localSize = 8;
    Rigid local[localSize];
    unsigned firstLocal[maxBodies];
    unsigned numPairs, armParts;
    // At most one slab of local static patches per body, in SDK order.
    DEV void loadLocal(Inputs in, unsigned j, unsigned active) {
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
        if (count) {
            auto& w = in.s->iterativeData;
            unsigned base = in.d->mRigidStaticContactStartIndices[j - first];
            for (unsigned i = 0; i < count; ++i) {
                auto& b = w.blockConstraintBatch[base + i];
                local[firstLocal[j] + i].load(w, b, __popc(b.mask & ((1u << (j - first)) - 1)));
            }
        }
        __syncwarp();
    }
    DEV void applyLocal(Inputs in, unsigned id, float elapsed, bool save) {
        unsigned r = id - in.d->islandContextPool[0].mBodyStartIndex;
        unsigned count = in.d->mRigidStaticContactCounts[r];
        auto& w = in.s->iterativeData;
        if (count) {
            State other{{Vec(0.f), Vec(0.f)}, Vec(0.f), Vec(0.f)};
            unsigned start = in.d->mRigidStaticContactStartIndices[r];
            for (unsigned i = 0; i < count; ++i) {
                auto& p = local[firstLocal[id] + i];
                p.step(body[id], other, 1.f, 1.f, elapsed);
                if (save) {
                    auto& b = w.blockConstraintBatch[start + i];
                    p.flush(w, b, __popc(b.mask & ((1u << r) - 1)));
                }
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

    // All 224 threads arrive after publishing base states and clearing
    // masks, again after marking active slabs, and after every partition.
    // Warp zero and the pair warps execute different instruction streams.
    DEV void meet() {
        static_assert(maxPairs + 32 == 224);
        asm volatile("bar.sync 2, 224;" ::: "memory");
    }
    __device__ __noinline__ void pairSolve(Inputs in, unsigned j, TreeStorage* plan, float elapsed,
                                           unsigned repeats) {
        auto& w = in.s->iterativeData;
        bool live = j < plan->numPairs;
        PairLane row{};
        Rigid patch;
        unsigned p = 0;
        if (live) {
            row = plan->rows[j];
            patch.load(w, w.blockConstraintBatch[row.batch], row.slot);
            while (j >= plan->pairEnd[p]) ++p;
        }
        unsigned id = in.d->numArticBatches + 2 * j, a = row.left, b = row.right;
        for (unsigned z = 0; z < repeats; ++z) {
            meet();
            if (live) {
                if (patch.active(body[a], body[b], elapsed)) {
                    atomicOr(mask + a, 1u << row.slab);
                    atomicOr(mask + b, 1u << row.slab);
                }
                carried[id] = body[a];
                carried[id + 1] = body[b];
            }
            meet();
            for (unsigned k = 0; k < in.loops; ++k) {
                if (live && p == k) {
                    State va{carried[id], body[a].x, body[a].r};
                    State vb{carried[id + 1], body[b].x, body[b].r};
                    float ra = max(1, __popc(mask[a])), rb = max(1, __popc(mask[b]));
                    patch.step(va, vb, ra, rb, elapsed);
                    forward(a, id, row.destA, va);
                    forward(b, id + 1, row.destB, vb);
                }
                meet();
            }
            elapsed += in.s->stepDt;
        }
        if (live) patch.flush(w, w.blockConstraintBatch[row.batch], row.slot);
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
        if (numPairs) meet();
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
                atomicOr(mask + r, 1u << slab[i]);
                atomicOr(mask + maxBodies, 1u << slab[i]);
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
        if (j < slabs) affected[j] = ~0u;
        __syncwarp();
        unsigned ac = max(1, __popc(mask[maxBodies]));
        if (i < end[p]) {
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
            unsigned rc = max(1, __popc(mask[r]));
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
        unsigned ns = in.d->numSlabs;
        markActive(in, j, in.d->numArticBatches, affectedBodies, load);
        if (numPairs) meet();
        for (unsigned p = 0; p < in.loops; ++p) {
            if (p < armParts) partition(in, j, p, ns, save);
            if (numPairs) meet();
        }
        auto& island = in.d->islandContextPool[0];
        for (unsigned r = island.mBodyStartIndex; r < in.d->numSolverBodies; ++r) {
            if (!(affectedBodies & (1u << r))) continue;
            Velocity z{Vec(0.f), Vec(0.f)};
            if (j < ns &&
                in.d->solverBodyReferences[(r - island.mBodyStartIndex) * ns + j].mRemappedBodyIndex != ~0u)
                z = carried[outputSlot[r][j]] - body[r];
            for (unsigned k = 16; k; k >>= 1) z.reduce(k);
            if (!j) {
                float scale = 1.f / float(max(1, __popc(mask[r])));
                body[r] += z * scale;
            }
        }
        __syncwarp();
        // No other block touches an active body. Keep its state in shared
        // memory until the last iteration, then publish the averaged result
        // and the initial velocities for PhysX's next position iteration.
        if (j >= island.mBodyStartIndex && j < in.d->numSolverBodies && (affectedBodies & (1u << j))) {
            auto& w = in.s->iterativeData;
            if (affectedBodies != ~0u) {
                applyLocal(in, j, elapsed, save);
                auto& tx = in.d->solverBodyTxIDataPool[j];
                body[j].advance(tx, in.s->stepDt);
                if (save) {
                    auto* refs = in.d->solverBodyReferences + (j - island.mBodyStartIndex) * ns;
                    for (unsigned i = 0; i < ns; ++i)
                        if (refs[i].mRemappedBodyIndex != ~0u)
                            body[j].write(w.solverBodyVelPool + refs[i].mRemappedBodyIndex, 32);
                }
            }
            if (save)
                body[j].write(w.solverBodyVelPool + in.d->accumulatedBodyDeltaVOffset + j, in.d->numSolverBodies);
        }
        __syncwarp();
    }
};
static_assert(sizeof(Branch) <= 100352);
