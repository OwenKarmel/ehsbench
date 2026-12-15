// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// A hand and a movable object interact via extended TGS contacts. Keep
// both spatial responses, since both velocities change after each row.
struct Grasp : Rigid {
    V dv0[10], dv1[10];
    float cfm, minForce;
    DEV void load(IterativeSolveDataTGS& w, const Batch& b, unsigned slot) {
        Rigid::load(w, b, slot);
        auto& h = w.blockContactHeaders[b.mConstraintBatchIndex];
        cfm = h.cfm[slot];
        minForce = h.minNormalForce[slot];
        for (int i = 0; i < nn + nf; i++) {
            auto& row = w.artiResponse[b.mArticulationResponseIndex + i];
            dv0[i] = BaseJoint::responseA(row, slot);
            dv1[i] = BaseJoint::responseB(row, slot);
        }
    }
    DEV float velocity(const Row& p, Vec dir, V a, V b) const {
        float x = a.top.dot(p.ra) + a.bottom.dot(dir);
        float y = b.top.dot(p.rb) + b.bottom.dot(dir);
        return x - y;
    }
    DEV float normalForce(const NormalRow& p, V a, V b, V x, V y, float delta, float time, float ra,
                          float rb) const {
        float r = p.response(ra, rb);
        float inv = r > 0.f ? 1.f / (r + cfm) : 0.f;
        float v = velocity(p, normal, a, b);
        float shift = delta + x.top.dot(p.ra) - y.top.dot(p.rb) - p.target * time;
        float bias = inv * PxMin(-maxPenBias, p.bias * PxMax(-FLT_MAX, p.error + shift));
        float df = bias - (v - p.target) * inv;
        return fminf(p.applied + fmaxf(df, -p.applied), p.maxImpulse);
    }
    DEV float tangentForce(const FrictionRow& p, Vec dir, V a, V b, V x, V y, float delta, float time,
                           float ra, float rb) const {
        float r = p.response(ra, rb);
        float mult = r > PX_EPS_REAL ? cb / (r + cfm) : 0.f;
        float v = velocity(p, dir, a, b);
        float err = p.error - p.target * time + (p.ra.dot(x.top) - p.rb.dot(y.top) + delta);
        float f = p.applied - (err * fb - p.target) * mult;
        return f - v * mult;
    }
    DEV void apply(Row& p, unsigned i, Vec dir, float f, V& a, V& b, V& ia, V& ib, float ra, float rb) const {
        float d = f - p.applied;
        p.applied = f;
        a += (dv0[i] * ra) * d;
        b += (dv1[i] * rb) * d;
        ia.top -= dir * d;
        ia.bottom -= p.ra * d;
        ib.top += dir * d;
        ib.bottom += p.rb * d;
    }
    DEV bool active(V a, V b, V x, V y, float time) const {
        float delta = normal.dot(x.bottom - y.bottom);
        bool active = false;
#pragma unroll 2
        for (unsigned i = 0; i < 6; i++)
            if (i < nn) {
                auto& p = point[i];
                float f = normalForce(p, a, b, x, y, delta, time, 1.f, 1.f);
                active |= fabsf(f - p.applied) > 1.e-8f;
            }
        return active;
    }
    DEV void step(V& a, V& b, V x, V y, float time, V& ia, V& ib, float ra, float rb) {
        Vec diff = x.bottom - y.bottom;
        float delta = normal.dot(diff);
        float sum = 0.f;
#pragma unroll 2
        for (unsigned i = 0; i < 6; i++)
            if (i < nn) {
                auto& p = point[i];
                float f = normalForce(p, a, b, x, y, delta, time, ra, rb);
                apply(p, i, normal, f, a, b, ia, ib, ra, rb);
                sum += f;
            }
        sum = PxMax(sum, minForce);
        float s = staticMu * sum, d = dynMu * sum;
        broken = 0;
#pragma unroll 2
        for (unsigned i = 0; i < 4; i += 2)
            if (i < nf) {
                auto& p = friction[i];
                auto& q = friction[i + 1];
                float f = tangentForce(p, tan0, a, b, x, y, tan0.dot(diff), time, ra, rb);
                float g = tangentForce(q, tan1, a, b, x, y, tan1.dot(diff), time, ra, rb);
                float m = PxSqrt(f * f + g * g);
                bool clamp = m > s;
                broken |= clamp;
                float r = clamp ? fminf(d, m) / m : 1.f;
                apply(p, nn + i, tan0, f * r, a, b, ia, ib, ra, rb);
                apply(q, nn + i + 1, tan1, g * r, a, b, ia, ib, ra, rb);
            }
        ia = ia.scale(scales.x * ra, scales.z * ra);
        ib = ib.scale(scales.y * rb, scales.w * rb);
    }
};
