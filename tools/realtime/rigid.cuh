// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
DEV Vec xyz(float4 v) { return Vec(v.x, v.y, v.z); }
// The baseline rounds the mass-split average before adding it to the
// current velocity. The explicit products preserve this rounding.
struct Velocity {
    Vec v, w;
    DEV Velocity operator-(const Velocity& r) const { return {v - r.v, w - r.w}; }
    DEV Velocity& operator+=(const Velocity& r) {
        v += r.v;
        w += r.w;
        return *this;
    }
    DEV Velocity operator*(float s) const {
        return {Vec(__fmul_rn(v.x, s), __fmul_rn(v.y, s), __fmul_rn(v.z, s)),
                Vec(__fmul_rn(w.x, s), __fmul_rn(w.y, s), __fmul_rn(w.z, s))};
    }
    DEV void reduce(int n) {
        v.x += __shfl_xor_sync(FULL_MASK, v.x, n);
        v.y += __shfl_xor_sync(FULL_MASK, v.y, n);
        v.z += __shfl_xor_sync(FULL_MASK, v.z, n);
        w.x += __shfl_xor_sync(FULL_MASK, w.x, n);
        w.y += __shfl_xor_sync(FULL_MASK, w.y, n);
        w.z += __shfl_xor_sync(FULL_MASK, w.z, n);
    }
};
struct State : Velocity {
    Vec x, r;
    DEV void read(float4* pool, int stride) {
        float4 a = pool[0], b = pool[stride], c = pool[2 * stride];
        v = xyz(a);
        w = Vec(a.w, b.x, b.y);
        x = Vec(b.z, b.w, c.x);
        r = Vec(c.y, c.z, c.w);
    }
    DEV void write(float4* pool, int stride) {
        pool[0] = make_float4(v.x, v.y, v.z, w.x);
        pool[stride] = make_float4(w.y, w.z, x.x, x.y);
        pool[2 * stride] = make_float4(x.z, r.x, r.y, r.z);
    }
    DEV void advance(PxgSolverTxIData& t, float dt) {
        const auto& m = t.sqrtInvInertia;
        Vec angular =
            Vec(__fmul_rn(m.column1.x, w.y), __fmul_rn(m.column1.y, w.y), __fmul_rn(m.column1.z, w.y));
        angular += m.column0 * w.x;
        angular += m.column2 * w.z;
        Vec d(__fmul_rn(v.x, dt), __fmul_rn(v.y, dt), __fmul_rn(v.z, dt));
        x += d;
        r += w * dt;
        float w2 = angular.magnitudeSquared();
        if (w2 != 0.f) {
            float mag = PxSqrt(w2);
            float v = mag * .5f * dt;
            float s, c;
            __sincosf(v, &s, &c);
            s /= mag;
            Vec tmp = angular * s;
            PxQuat q(tmp.x, tmp.y, tmp.z, 0);
            auto result = q * t.deltaBody2World.q;
            result += t.deltaBody2World.q * c;
            t.deltaBody2World.q = result.getNormalized();
        }
        t.deltaBody2World.p += d;
    }
};
struct Row {
    Vec ra, rb;
    float target, applied, resp0, resp1, error;
    DEV float response(float a, float b) const {
        float x = a * resp0;
        float y = b * resp1;
        return x + y;
    }
};
struct NormalRow : Row {
    float maxImpulse, bias;
    DEV float impulse(float relVel, const State& a, const State& b, float deltaV, float elapsed,
                      float maxPenBias, float refA, float refB) const {
        float unit = response(refA, refB);
        float recip = unit > 0.f ? 1.f / unit : 0.f;
        float v0 = a.w.dot(ra), v1 = b.w.dot(rb);
        float vel = relVel + (v0 - v1);
        float sep = PxMax(-FLT_MAX, error + deltaV + a.r.dot(ra) - b.r.dot(rb));
        float biased = recip * fminf(-maxPenBias, bias * (sep - target * elapsed));
        float delta = biased - (vel - target) * recip;
        return fminf(applied + fmaxf(delta, -applied), maxImpulse);
    }
};
struct FrictionRow : Row {
    DEV float impulse(const State& a, const State& b, const Vec& dir, float relDelta, float elapsed,
                      float refA, float refB, float cb, float fb) const {
        float resp = response(refA, refB);
        float mult = resp > 0.f ? cb / resp : 0.f;
        float v0 = a.w.dot(ra) + a.v.dot(dir);
        float v1 = b.w.dot(rb) + b.v.dot(dir);
        float vel = v0 - v1;
        float err = error - target * elapsed + ra.dot(a.r) - rb.dot(b.r) + relDelta;
        float bias = err * fb;
        float tmp = applied - (bias - target) * mult;
        return tmp - vel * mult;
    }
};
// One PhysX contact patch. The GPU solver stores rows by batch and lane.
// Load the rows once, preserving the order of normal and friction solves
// and the order in which each updates the linear and angular velocities.
struct Rigid {
    unsigned nn, nf, broken;
    float4 scales;
    Vec normal, tan0, tan1;
    float maxPenBias, staticMu, dynMu, cb, fb;
    NormalRow point[6];
    FrictionRow friction[4];

    DEV void load(IterativeSolveDataTGS& w, const Batch& b, int l) {
        auto& h = w.blockContactHeaders[b.mConstraintBatchIndex];
        auto& f = w.blockFrictionHeaders[b.mConstraintBatchIndex];
        nn = h.numNormalConstr[l];
        nf = f.numFrictionConstr[l];
        broken = f.broken[l];
        scales = h.invMass0_1_angDom0_1[l];
        normal = xyz(h.normal_staticFriction[l]);
        staticMu = h.normal_staticFriction[l].w;
        dynMu = f.dynamicFriction[l];
        maxPenBias = h.maxPenBias[l];
        cb = h.biasCoefficient[l];
        fb = f.biasCoefficient[l];
        tan0 = xyz(f.frictionNormals[0][l]);
        tan1 = xyz(f.frictionNormals[1][l]);
#pragma unroll
        for (int k = 0; k < 6; ++k)
            if (k < nn) {
                auto& c = w.blockContactPoints[b.startConstraintIndex + k];
                auto& p = point[k];
                p.ra = xyz(c.raXn_extraCoeff[l]);
                p.rb = xyz(c.rbXn_targetVelW[l]);
                p.target = c.rbXn_targetVelW[l].w;
                p.applied = c.appliedForce[l];
                p.resp0 = c.resp0[l];
                p.resp1 = c.resp1[l];
                p.error = c.separation[l];
                p.maxImpulse = c.maxImpulse[l];
                p.bias = c.biasCoefficient[l];
            }
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (k < nf) {
                auto& c = w.blockFrictions[b.startFrictionIndex + k];
                auto& p = friction[k];
                p.ra = xyz(c.raXn_error[l]);
                p.rb = xyz(c.rbXn_targetVelW[l]);
                p.target = c.rbXn_targetVelW[l].w;
                p.applied = c.appliedForce[l];
                p.resp0 = c.resp0[l];
                p.resp1 = c.resp1[l];
                p.error = c.raXn_error[l].w;
            }
    }
    DEV void flush(IterativeSolveDataTGS& w, const Batch& b, int l) {
        w.blockFrictionHeaders[b.mConstraintBatchIndex].broken[l] = broken;
#pragma unroll
        for (int k = 0; k < 6; ++k)
            if (k < nn) w.blockContactPoints[b.startConstraintIndex + k].appliedForce[l] = point[k].applied;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            if (k < nf) w.blockFrictions[b.startFrictionIndex + k].appliedForce[l] = friction[k].applied;
    }
    DEV bool active(const State& a, const State& b, float elapsed) const {
        float deltaV = normal.dot(a.x - b.x);
        float relVel = (a.v - b.v).dot(normal);
        bool yes = false;
#pragma unroll
        for (int k = 0; k < 6; ++k)
            if (k < nn) {
                float force = point[k].impulse(relVel, a, b, deltaV, elapsed, maxPenBias, 1.f, 1.f);
                yes |= fabsf(force - point[k].applied) > 1.e-8f;
            }
        return yes;
    }
    DEV void step(State& a, State& b, float refA, float refB, float elapsed) {
        if (!nn) return;
        float im0 = refA * scales.x, im1 = refB * scales.y, dom0 = refA * scales.z, dom1 = refB * scales.w;
        auto motion = a.x - b.x;
        float deltaV = normal.dot(motion);
        float relVel = (a.v - b.v).dot(normal);
        float sum = 0.f, imp = 0.f;
#pragma unroll
        for (int k = 0; k < 6; ++k)
            if (k < nn) {
                auto& p = point[k];
                float f = p.impulse(relVel, a, b, deltaV, elapsed, maxPenBias, refA, refB);
                float df = f - p.applied;
                sum += df;
                // The SDK rounds both mass products before the sum, then
                // applies the impulse with a single fused multiply-add.
                relVel = __fmaf_rn(__fadd_rn(im0, im1), df, relVel);
                a.w += p.ra * (df * dom0);
                b.w -= p.rb * (df * dom1);
                p.applied = f;
                imp += f;
            }
        a.v += (normal * im0) * sum;
        b.v -= (normal * im1) * sum;
        if (nf) {
            float s = staticMu * imp, d = dynMu * imp;
            broken = 0;
#pragma unroll
            for (int k = 0; k < 4; k += 2)
                if (k < nf) {
                    auto& p = friction[k];
                    auto& q = friction[k + 1];
                    float f = p.impulse(a, b, tan0, motion.dot(tan0), elapsed, refA, refB, cb, fb);
                    float g = q.impulse(a, b, tan1, motion.dot(tan1), elapsed, refA, refB, cb, fb);
                    float m = PxSqrt(f * f + g * g);
                    bool clamp = m > s;
                    broken |= clamp;
                    float scale = clamp ? fminf(d, m) / m : 1.f;
                    float d0 = f * scale - p.applied, d1 = g * scale - q.applied;
                    a.v += (tan0 * im0) * d0;
                    b.v -= (tan0 * im1) * d0;
                    a.w += p.ra * (d0 * dom0);
                    b.w -= p.rb * (d0 * dom1);
                    a.v += (tan1 * im0) * d1;
                    b.v -= (tan1 * im1) * d1;
                    a.w += q.ra * (d1 * dom0);
                    b.w -= q.rb * (d1 * dom1);
                    p.applied = f * scale;
                    q.applied = g * scale;
                }
        }
    }
};

// Common four-point table contact. With a stationary second body and no
// velocity targets, the inverse responses stay constant in the inner loop.
struct Fixed {
    struct N {
        Vec ra;
        float rec, error, bias, applied;
    } point[4];
    struct F {
        Vec ra;
        float mult, error, applied;
        DEV float impulse(const State& a, const Vec& dir, float relDelta, float fb) const {
            float v0 = a.w.dot(ra) + a.v.dot(dir);
            float err = error + ra.dot(a.r) + relDelta;
            float bias = err * fb;
            float tmp = applied - bias * mult;
            return tmp - v0 * mult;
        }
    } friction[4];
    Vec normal, tan0, tan1;
    float maxPenBias, staticMu, dynMu, fb, im;
    unsigned broken;
    DEV void init(const Rigid& p, unsigned nn = 4, unsigned nf = 4) {
        normal = p.normal;
        tan0 = p.tan0;
        tan1 = p.tan1;
        maxPenBias = p.maxPenBias;
        staticMu = p.staticMu;
        dynMu = p.dynMu;
        fb = p.fb;
        im = p.scales.x;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < nn) {
                auto& x = p.point[j];
                float u = x.resp0 + x.resp1;
                point[j] = {x.ra, u > 0.f ? 1.f / u : 0.f, x.error, x.bias, x.applied};
            }
            if (j < nf) {
                auto& y = p.friction[j];
                float v = y.resp0 + y.resp1;
                friction[j] = {y.ra, v > 0.f ? p.cb / v : 0.f, y.error, y.applied};
            }
        }
    }
    DEV void store(Rigid& p, unsigned nn = 4, unsigned nf = 4) const {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < nn) p.point[j].applied = point[j].applied;
            if (j < nf) p.friction[j].applied = friction[j].applied;
        }
        p.broken = broken;
    }
    DEV void step(State& a, unsigned nn = 4, unsigned nf = 4) {
        if (!nn) return;
        float deltaV = normal.dot(a.x);
        float relVel = a.v.dot(normal);
        float sum = 0.f, imp = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= nn) break;
            auto& p = point[k];
            float vel = relVel + a.w.dot(p.ra);
            float sep = PxMax(-FLT_MAX, p.error + deltaV + a.r.dot(p.ra));
            float bias = p.rec * fminf(-maxPenBias, p.bias * sep);
            float f = fminf(p.applied + fmaxf(bias - vel * p.rec, -p.applied), FLT_MAX);
            float df = f - p.applied;
            sum += df;
            relVel = __fmaf_rn(im, df, relVel);
            a.w += p.ra * df;
            p.applied = f;
            imp += f;
        }
        a.v += (normal * im) * sum;
        if (!nf) return;
        float s = staticMu * imp, d = dynMu * imp;
        unsigned br = 0;
#pragma unroll
        for (int k = 0; k < 4; k += 2) {
            if (k >= nf) break;
            auto& p = friction[k];
            auto& q = friction[k + 1];
            float f = p.impulse(a, tan0, a.x.dot(tan0), fb);
            float g = q.impulse(a, tan1, a.x.dot(tan1), fb);
            float m = PxSqrt(f * f + g * g);
            bool clamp = m > s;
            br |= clamp;
            float scale = clamp ? fminf(d, m) / m : 1.f;
            float d0 = f * scale - p.applied, d1 = g * scale - q.applied;
            a.v += (tan0 * im) * d0;
            a.w += p.ra * d0;
            a.v += (tan1 * im) * d1;
            a.w += q.ra * d1;
            p.applied = f * scale;
            q.applied = g * scale;
        }
        broken = br;
    }
};

// A stationary surface with zero velocity targets needs only the
// moving end of each row. Keep the general solve for a whole body if
// even one patch could modify the other endpoint or limit its impulse.
struct Surface : Fixed {
    unsigned nn, nf;
    static DEV bool accepts(const Rigid& p) {
        if (p.nn > 4 || p.nf > 4 || (p.nf & 1) || p.scales.y || p.scales.z != 1.f) return false;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (j < p.nn && (p.point[j].target || p.point[j].maxImpulse != FLT_MAX || !p.point[j].rb.isZero()))
                return false;
            if (j < p.nf && (p.friction[j].target || !p.friction[j].rb.isZero())) return false;
        }
        return true;
    }
    DEV void init(const Rigid& p) {
        nn = p.nn;
        nf = p.nf;
        broken = p.broken;
        Fixed::init(p, nn, nf);
    }
    DEV void save(Rigid& p) const { Fixed::store(p, nn, nf); }
    DEV void step(State& a) { Fixed::step(a, nn, nf); }
};
