// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
constexpr unsigned SLABS = 256, NB = 6;
// Static patches do not change type during the position solve.
union StaticPatch {
    Fixed fixed;
    Rigid general;
};
struct Smem {
    State body[NB];
    Velocity delta[(NB - 1) * SLABS];
    float scale[NB];
    unsigned count[NB + 2];
    StaticPatch stat[48];
    bool simple[48];
    State result[2 * NB];
    unsigned start[NB];
    unsigned ns[NB];
};
struct Coupled : Smem {
    ArmSolver arm[2];
    V impulse[maxTouches];
    Grasp touch[maxTouches];
};
static_assert(sizeof(Coupled) <= 100352, "too big");
DEV unsigned decode(unsigned n) { return (n / 96) * 32 + n % 32; }

// Both arm warps exchange the same four barriers with the six rigid-body
// warps per iteration. The latter have a separate barrier for table contacts.
template <bool coupled> DEV void exchange() {
    if (coupled)
        asm volatile("bar.sync 2, 256;" ::: "memory");
    else
        __syncthreads();
}
__device__ __noinline__ void coupledArms(Inputs in, const Plan* plan, Coupled& group) {
    auto& sh = group;
    auto& w = in.s->iterativeData;
    unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    unsigned batches = in.d->numBatches;
    unsigned moving = plan->moving;
    unsigned out = (batches + in.d->numArticBatches) * 192;
    unsigned armId = warp - 6;
    bool armWarp = armId < in.a->nbArticulations;
    if (armWarp) {
        auto& arm = group.arm[armId];
        arm.load(in, armId);
        if (!lane) {
            arm.gravity(in, armId);
            arm.mount.load(in, armId);
        }
    }
    // Each lane handles one contact, including its original slot in the batch.
    bool touching = warp == 7 && lane < moving;
    unsigned ci = 0, slot = 0, link = 0, ai = 0, ri = 0, di = 0;
    bool firstArm = false;
    if (touching) {
        auto index = plan->touch[lane];
        ci = index.batch;
        slot = index.slot;
        auto& b = w.blockConstraintBatch[ci];
        ai = index.arm;
        link = index.link;
        group.touch[lane].load(w, b, slot);
        firstArm = b.bodyANodeIndex[slot].isArticulation();
        ri = firstArm ? b.bodyBIndex[slot] : b.bodyAIndex[slot];
        di = decode((firstArm ? b.remappedBodyBIndex[slot] : b.remappedBodyAIndex[slot]) - out);
    }
    // One lane owns each link. Consume set bits in ascending order so
    // splitting the sums across links preserves the original addition order.
    static_assert(maxTouches <= 32);
    unsigned mask = 0;
    if (armWarp) {
        for (unsigned i = 0; i < moving; ++i) {
            auto entry = plan->touch[i];
            if (entry.arm == armId && entry.link == lane) mask |= 1u << i;
        }
    }
    float dt = in.s->stepDt;
    auto* pool = w.solverBodyVelPool;
    float elapsed = dt;
    for (int iteration = 0; iteration < in.loops; iteration++) {
        if (armWarp) {
            group.arm[armId].external(lane);
            if (!lane) sh.count[NB + armId] = 0;
        }
        exchange<true>();
        V v0, v1, d0, d1;
        if (touching) {
            auto& l = group.arm[ai].l[link];
            auto& body = sh.body[ri];
            V rv(body.w, body.v), rd(body.r, body.x);
            v0 = firstArm ? l.v : rv;
            d0 = firstArm ? l.dm : rd;
            v1 = firstArm ? rv : l.v;
            d1 = firstArm ? rd : l.dm;
            if (group.touch[lane].active(v0, v1, d0, d1, elapsed)) {
                atomicAdd(sh.count + ri, 1);
                atomicAdd(sh.count + NB + ai, 1);
            }
            if (iteration == in.loops - 1) {
                State s;
                s.v = l.v.bottom;
                s.w = l.v.top;
                s.x = l.dm.bottom;
                s.r = l.dm.top;
                s.write(pool + ci * 192 + slot + (firstArm ? 0 : 96), 32);
            }
        }
        exchange<true>();
        if (touching) {
            V ia = V::Zero(), ib = V::Zero();
            float rc = max(1u, sh.count[ri]), ac = max(1u, sh.count[NB + ai]);
            group.touch[lane].step(v0, v1, d0, d1, elapsed, ia, ib, firstArm ? ac : rc, firstArm ? rc : ac);
            V vr = firstArm ? v1 : v0;
            group.impulse[lane] = firstArm ? ia : ib;
            sh.delta[di] = Velocity{vr.bottom, vr.top} - sh.body[ri];
        }
        exchange<true>();
        if (armWarp) {
            auto& arm = group.arm[armId];
            if (mask) {
                float scale = 1.f / float(max(1u, sh.count[NB + armId]));
                V sum = V::Zero();
                for (unsigned field = mask; field; field &= field - 1)
                    sum += group.impulse[__ffs(field) - 1] * scale;
                arm.l[lane].imp = sum;
            }
            __syncwarp();
            if (!lane) {
                if (arm.simple) arm.internal<true, true>(in, armId, elapsed);
                else arm.internal<true, false>(in, armId, elapsed);
                arm.propagate();
            }
            __syncwarp();
            if (lane < arm.n) arm.integrate(lane, dt, armId);
            __syncwarp();
        }
        elapsed += dt;
        exchange<true>();
    }
    if (armWarp) {
        auto& arm = group.arm[armId];
        if (!lane) arm.mount.store(in);
        arm.store(in, armId);
    }
    if (touching) group.touch[lane].flush(w, w.blockConstraintBatch[ci], slot);
    if (touching) sh.body[ri].write(pool + ci * 192 + slot + (firstArm ? 96 : 0), 32);
}
// One block is enough for a small island. Warp reductions must follow
// PhysX's remapped slot order even when most slots are empty.
template <bool coupled> DEV void solveRigids(Inputs in, const Plan* plan) {
    extern __shared__ __align__(16) char scratch[];
    auto& sh = *reinterpret_cast<Smem*>(scratch);
    auto& w = in.s->iterativeData;
    unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    unsigned n = in.d->numSolverBodies, off = in.d->accumulatedBodyDeltaVOffset;
    unsigned slabs = in.d->numSlabs, batches = in.d->numBatches;
    unsigned moving = coupled ? in.d->numArticBatches : 0;
    unsigned out = (batches + moving) * 192;
    auto& group = *reinterpret_cast<Coupled*>(scratch);
    float dt = in.s->stepDt;
    Vec g = in.g * dt;
    auto* pool = w.solverBodyVelPool;
    auto* tx = in.d->solverBodyTxIDataPool;
    PxgSolverTxIData inertia;
    if (t < n) {
        sh.body[t].read(pool + off + t, n);
        sh.count[t] = 0;
        sh.ns[t] = 0;
        sh.start[t] = 0;
        if (t) {
            auto& data = in.d->solverBodyDataPool[t];
            auto& bs = in.d->mBodySimBufferDeviceData[data.islandNodeIndex.index()];
            sh.scale[t] = bs.disableGravity ? 0.f : bs.sleepAngVelAccXYZ_accelScaleW.w;
            sh.ns[t] = in.d->mRigidStaticContactCounts[t - 1];
            for (unsigned j = 1; j < t; j++) sh.start[t] += in.d->mRigidStaticContactCounts[j - 1];
            inertia = tx[t];
        }
    }
    Velocity zero{Vec(0.f), Vec(0.f)};
#pragma unroll
    for (int j = 0; j < NB - 1; j++) sh.delta[t + 256 * j] = zero;
    __syncthreads();
    if (coupled && warp >= 6) {
        coupledArms(in, plan, group);
        return;
    }

    unsigned sid = t / 32 + 1, k = t % 32;
    unsigned sIndex = 0, idx = 0;
    bool isStatic = sid < n && k < sh.ns[sid];
    if (isStatic) {
        sIndex = in.d->mRigidStaticContactStartIndices[sid - 1] + k;
        Batch& b = w.blockConstraintBatch[sIndex];
        idx = __popc(b.mask & ((1u << (sid - 1)) - 1));
        auto index = sh.start[sid] + k;
        Rigid p;
        p.load(w, b, idx);
        bool simple = p.nn == 4 && p.nf == 4 && p.scales.y == 0.f && p.scales.z == 1.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            auto& x = p.point[j];
            auto& y = p.friction[j];
            simple = simple && x.target == 0.f && x.maxImpulse == FLT_MAX && y.target == 0.f &&
                     x.rb.isZero() && y.rb.isZero();
        }
        sh.simple[index] = simple;
        if (simple)
            sh.stat[index].fixed.init(p);
        else
            sh.stat[index].general = p;
    }
    Rigid dyn;
    unsigned a = 0, b = 0, oa = 0, ob = 0;
    bool active = t < plan->contacts;
    unsigned batch = 0, slot = 0;
    if (active) {
        batch = plan->index[t].x;
        slot = plan->index[t].y;
    }
    if (active) {
        auto& c = w.blockConstraintBatch[batch];
        dyn.load(w, c, slot);
        a = c.bodyAIndex[slot];
        b = c.bodyBIndex[slot];
        oa = decode(c.remappedBodyAIndex[slot] - out);
        ob = decode(c.remappedBodyBIndex[slot] - out);
        if (!in.a) {
            // With no articulations awake PhysX uses solveWholeIslandTGS,
            // which reads the per-slab slots in their original order.
            oa = (a - 1) * slabs + c.slabId[slot];
            ob = (b - 1) * slabs + c.slabId[slot];
        }
    }
    unsigned id = warp + 1;
    unsigned stid = t / 2 + 1;
    float elapsed = dt;

    unsigned first = stid < n ? sh.start[stid] : 0;
    unsigned last = stid < n ? sh.ns[stid] : 0;
    // One iteration here replaces a complete gravity, solve, average,
    // static solve and transform update sequence.
    for (int iteration = 0; iteration < in.loops; iteration++) {
        if (t && t < n) {
            sh.body[t].v += g * sh.scale[t];
            sh.count[t] = 0;
        }
        exchange<coupled>();
        State x, y;
        if (active) {
            x = sh.body[a];
            y = sh.body[b];
            if (dyn.active(x, y, elapsed)) {
                atomicAdd(sh.count + a, 1);
                atomicAdd(sh.count + b, 1);
            }
        }
        exchange<coupled>();
        if (active) {
            float ra = (float)max(1, sh.count[a]), rb = (float)max(1, sh.count[b]);
            dyn.step(x, y, ra, rb, elapsed);
            sh.delta[oa] = x - sh.body[a];
            sh.delta[ob] = y - sh.body[b];
        }
        exchange<coupled>();
        if (id < n) {
            Velocity sum = zero;
#pragma unroll
            for (unsigned j = lane; j < SLABS; j += 32)
                if (j < slabs) sum += sh.delta[(id - 1) * slabs + j];
#pragma unroll
            for (int j = 16; j; j >>= 1) sum.reduce(j);
            if (!lane) {
                float r = 1.f / (float)max(1, sh.count[id]);
                sh.body[id] += sum * r;
            }
        }
        if (coupled) {
            if (warp < 6) asm volatile("bar.sync 1, 192;" ::: "memory");
        } else
            __syncthreads();
        // Static contacts are sequential within each 16-patch slab.
        if (stid < n && (t % 2) * 16 < last) {
            auto z = sh.body[stid];
            State other{zero, Vec(0.f), Vec(0.f)};
            unsigned begin = (t % 2) * 16;
            unsigned end = min(last, begin + 16);
            for (unsigned j = begin; j < end; j++) {
                if (sh.simple[first + j])
                    sh.stat[first + j].fixed.step(z);
                else
                    sh.stat[first + j].general.step(z, other, 1.f, 1.f, elapsed);
            }
            sh.result[t] = z;
        }
        if (coupled) {
            if (warp < 6) asm volatile("bar.sync 1, 192;" ::: "memory");
        } else
            __syncthreads();
        if (t && t < n) {
            auto z = sh.body[t];
            if (sh.ns[t]) {
                z = sh.result[(t - 1) * 2];
                if (sh.ns[t] > 16) {
                    auto p = sh.result[(t - 1) * 2 + 1];
                    z.v = (z.v + p.v) * .5f;
                    z.w = (z.w + p.w) * .5f;
                    z.x.x = (z.x.x + p.x.x) * .5f;
                    z.x.y = (z.x.y + p.x.y) * .5f;
                }
            }
            z.advance(inertia, dt);
            sh.body[t] = z;
        }
        elapsed += dt;
        exchange<coupled>();
    }
    if (active) {
        dyn.flush(w, w.blockConstraintBatch[batch], slot);
        sh.body[a].write(pool + batch * 192 + slot, 32);
        sh.body[b].write(pool + batch * 192 + slot + 96, 32);
    }
    if (t && t < n) {
        sh.body[t].write(pool + off + t, n);
        tx[t] = inertia;
    }
    if (isStatic) {
        unsigned index = sh.start[sid] + k;
        auto& b = w.blockConstraintBatch[sIndex];
        if (sh.simple[index]) {
            Rigid p;
            p.nn = p.nf = 4;
            sh.stat[index].fixed.store(p);
            p.flush(w, b, idx);
        } else
            sh.stat[index].general.flush(w, b, idx);
    }
}
