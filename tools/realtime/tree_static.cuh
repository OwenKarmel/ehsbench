// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// Independent rigid bodies, with a serial chain of up to 16 constraint
// patches per slab and a fixed-order reduction across slabs.
constexpr unsigned maxWall = 144;
struct Wall {
    State state;
    State slab[maxWall / 16];
    Rigid patch[maxWall];
    DEV void step(Inputs in, unsigned id, float elapsed, unsigned repeats = 1) {
        auto& w = in.s->iterativeData;
        const unsigned j = threadIdx.x, n = in.d->numSolverBodies;
        unsigned count = in.d->mRigidStaticContactCounts[id - in.d->islandContextPool[0].mBodyStartIndex];
        auto* pool = w.solverBodyVelPool + in.d->accumulatedBodyDeltaVOffset + id;
        auto* tx = in.d->solverBodyTxIDataPool + id;
        unsigned start = in.d->mRigidStaticContactStartIndices[id - in.d->islandContextPool[0].mBodyStartIndex];
        unsigned slot = 0;
        if (j < count) {
            auto& b = w.blockConstraintBatch[start + j];
            slot = __popc(b.mask & ((1u << (id - in.d->islandContextPool[0].mBodyStartIndex)) - 1));
            patch[j].load(w, b, slot);
        }
        for (unsigned iteration = 0; iteration < repeats; ++iteration) {
            if (!j) {
                auto& data = in.d->solverBodyDataPool[id];
                auto& bs = in.d->mBodySimBufferDeviceData[data.islandNodeIndex.index()];
                float scale = bs.disableGravity ? 0.f : bs.sleepAngVelAccXYZ_accelScaleW.w;
                state.read(pool, n);
                if (!in.loops) state.v += (in.g * in.s->stepDt) * scale;
            }
            __syncthreads();
            if (j * 16 < count) {
                auto z = state;
                State other{{Vec(0.f), Vec(0.f)}, Vec(0.f), Vec(0.f)};
                for (unsigned k = j * 16; k < min(count, j * 16 + 16); k++)
                    patch[k].step(z, other, 1.f, 1.f, elapsed);
                slab[j] = z;
            }
            __syncthreads();
            if (!j) {
                if (count) {
                    State z = slab[0];
                    unsigned size = (count + 15) / 16;
                    for (int k = 1; k < size; ++k) {
                        z.v += slab[k].v;
                        z.w += slab[k].w;
                        z.x.x += slab[k].x.x;
                        z.x.y += slab[k].x.y;
                    }
                    float scale = 1.f / float(size);
                    z.v *= scale;
                    z.w *= scale;
                    z.x.x *= scale;
                    z.x.y *= scale;
                    state = z;
                }
                auto inertia = *tx;
                state.advance(inertia, in.s->stepDt);
                *tx = inertia;
                state.write(pool, n);
                if (in.loops) {
                    auto* refs = in.d->solverBodyReferences +
                                 (id - in.d->islandContextPool[0].mBodyStartIndex) * in.d->numSlabs;
                    for (unsigned i = 0; i < in.d->numSlabs; ++i)
                        if (refs[i].mRemappedBodyIndex != ~0u)
                            state.write(w.solverBodyVelPool + refs[i].mRemappedBodyIndex, 32);
                }
            }
            __syncthreads();
            elapsed += in.s->stepDt;
        }
        if (j < count) {
            patch[j].flush(w, w.blockConstraintBatch[start + j], slot);
        }
    }
};
static_assert(sizeof(Wall) <= 100352);
