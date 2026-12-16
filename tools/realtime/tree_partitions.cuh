// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// The solver carries split impulses through the closest shared ancestor
// between adjacent partitions. The last partition propagates to the root.
constexpr unsigned maxParts = 16, maxSlabs = 32, maxBodies = 32;
struct Branch : FixedTree {
    // Static and moving contacts grow into opposite ends of shared memory.
    // Larger manifolds retain the remaining rows in a separate device buffer.
    Grasp* extra;
    DEV Grasp& moving(unsigned i) { return i + staticCount < cached ? patch[cached - 1 - i] : extra[i]; }
    State body[maxBodies];
    unsigned mask[maxBodies + 1];
    unsigned end[maxParts], hold[maxParts], bits[maxParts];
    unsigned parentLink[maxPatches], object[maxPatches], slab[maxPatches], next[maxPatches];
    bool left[maxPatches];
    Velocity carried[maxPatches];
    unsigned outputSlot[maxBodies][maxSlabs];
    V impulses[maxSlabs], base;
    unsigned affected[maxSlabs];
    DEV void markActive(Inputs in, unsigned j, unsigned batches, unsigned affectedBodies, bool load) {
        if (j < n) l[j].imp = V::Zero();
        auto& w = in.s->iterativeData;
        if (load && j < in.loops) {
            end[j] = in.d->artiConstraintsPerPartition[j];
            hold[j] = in.a->mImpulseHoldingLink[j];
            bits[j] = unsigned(in.a->mPathToRootsPerPartition[j].bitField[0]);
        }
        unsigned nBodies = in.d->numSolverBodies, first = in.d->islandContextPool[0].mBodyStartIndex;
        if (j >= first && j < nBodies && (affectedBodies & (1u << j))) {
            auto& info = in.d->solverBodyDataPool[j];
            auto& bs = in.d->mBodySimBufferDeviceData[info.islandNodeIndex.index()];
            auto* pool = w.solverBodyVelPool + in.d->accumulatedBodyDeltaVOffset;
            body[j].read(pool + j, nBodies);
            if (!bs.disableGravity) body[j].v += (in.g * in.s->stepDt) * bs.sleepAngVelAccXYZ_accelScaleW.w;
        }
        mask[j] = 0;
        if (!j) mask[maxBodies] = 0;
        __syncwarp();
        unsigned stride = batches * 192;
        for (unsigned i = j; i < batches; i += 32) {
            auto& t = moving(i);
            if (load) {
                auto& b = w.blockConstraintBatch[i];
                bool a = b.bodyANodeIndex[0].isArticulation();
                unsigned r = a ? b.bodyBIndex[0] : b.bodyAIndex[0];
                unsigned l = (a ? b.bodyANodeIndex[0] : b.bodyBNodeIndex[0]).articulationLinkId();
                left[i] = a;
                parentLink[i] = l;
                object[i] = r;
                slab[i] = b.slabId[0];
                unsigned slot = a ? b.remappedBodyBIndex[0] : b.remappedBodyAIndex[0];
                unsigned out = slot - stride;
                next[i] = slot < stride ? slot / 192 : maxPatches + ((out / 96) * 32 + out % 32) % in.d->numSlabs;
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
                x.read(w.solverBodyVelPool + i * 192 + (a ? 0 : 96), 32);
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
                x.write(in.s->iterativeData.solverBodyVelPool + i * 192 + (a ? 0 : 96), 32);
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
            if (dest < maxPatches)
                carried[dest] = z;
            else {
                outputSlot[r][dest - maxPatches] = i;
                carried[i] = z;
            }
            if (save) t.flush(in.s->iterativeData, in.s->iterativeData.blockConstraintBatch[i], 0);
        }
        __syncwarp();
        if (!j) {
            float scale = 1.f / float(ac);
            for (unsigned s = 0; s < slabs; ++s)
                if (affected[s] != ~0u) l[affected[s]].imp += impulses[s] * scale;
            if (p + 1 < in.loops) {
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
        for (unsigned p = 0; p < in.loops; ++p) partition(in, j, p, ns, save);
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
                auto& w = in.s->iterativeData;
                if (affectedBodies != ~0u) {
                    auto& tx = in.d->solverBodyTxIDataPool[r];
                    body[r].advance(tx, in.s->stepDt);
                    auto* refs = in.d->solverBodyReferences + (r - island.mBodyStartIndex) * ns;
                    for (unsigned i = 0; i < ns; ++i)
                        if (refs[i].mRemappedBodyIndex != ~0u)
                            body[r].write(w.solverBodyVelPool + refs[i].mRemappedBodyIndex, 32);
                }
                body[r].write(w.solverBodyVelPool + in.d->accumulatedBodyDeltaVOffset + r, in.d->numSolverBodies);
            }
        }
        __syncwarp();
    }
};
static_assert(sizeof(Branch) <= 100352);
static_assert(sizeof(Grasp) * FixedTree::maxPatches <= (512u << 10));
