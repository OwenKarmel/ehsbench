// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// The arm base is attached to the bench by one six-row joint. Its
// colliders also touch the table. Cache the rows as a single column
// instead of chasing 32-lane batches on every position iteration.
struct BaseJoint {
    struct Constraint {
        Vec lin, ang;
        V dv;
        float applied, lower, upper, vmax, biasMin, biasMax, bias0, biasScale, rec, target, ascale;
    } row[6];
    Vec offset;
    float im, ia;
    DEV static V responseA(const PxgArticulationBlockResponse& r, int l) {
        V v;
        v.top = Vec(r.deltaRAAng_x[l], r.deltaRAAng_y[l], r.deltaRAAng_z[l]);
        v.bottom = Vec(r.deltaRALin_x[l], r.deltaRALin_y[l], r.deltaRALin_z[l]);
        return v;
    }
    DEV static V responseB(const PxgArticulationBlockResponse& r, int l) {
        V v;
        v.top = Vec(r.deltaRBAng_x[l], r.deltaRBAng_y[l], r.deltaRBAng_z[l]);
        v.bottom = Vec(r.deltaRBLin_x[l], r.deltaRBLin_y[l], r.deltaRBLin_z[l]);
        return v;
    }
    DEV bool load(IterativeSolveDataTGS& w, Batch& b, int l) {
        auto& h = w.blockJointConstraintHeaders[b.mConstraintBatchIndex];
        if (b.bodyANodeIndex[l].isArticulation() || !b.bodyBNodeIndex[l].isArticulation() ||
            h.rowCounts_breakable_orthoAxisCount[l].x != 6)
            return false;
        offset = xyz(h.rBWorld_invMass1D1[l]);
        im = h.rBWorld_invMass1D1[l].w;
        ia = h.invInertiaScale1[l];
        for (int j = 0; j < 6; j++) {
            auto& p = row[j];
            auto& c = w.blockJointConstraintRowsCon[b.startConstraintIndex + j];
            if (c.flags[l] & DY_SC_FLAG_SPRING) return false;
            p.lin = xyz(c.lin1XYZ_biasScaleOrCoeff1[l]);
            p.ang = xyz(c.ang1XYZ_velTargetOrCoeff3[l]);
            p.dv = responseB(w.artiResponse[b.mArticulationResponseIndex + j], l);
            p.applied = c.appliedForce[l];
            p.lower = c.minImpulse[l];
            p.upper = c.maxImpulse[l];
            p.biasMin = Dy::computeMinBiasTGS(c.flags[l], c.maxBias[l]);
            p.biasMax = c.maxBias[l];
            p.ascale = c.angularErrorScale[l];
            float unit = c.resp0[l] + c.resp1[l] + h.cfm[l];
            p.rec = Dy::computeRecipUnitResponse(unit, DY_ARTICULATION_MIN_RESPONSE);
            float vm;
            Dy::compute1dConstraintSolverConstantsTGS(
                false, false, c.geometricError[l], unit, p.rec, c.lin0XYZ_initBiasOrCoeff0[l].w,
                c.lin1XYZ_biasScaleOrCoeff1[l].w, c.ang0XYZ_velMultiplierOrCoeff2[l].w,
                c.ang1XYZ_velTargetOrCoeff3[l].w, p.biasScale, vm, p.bias0, p.target);
            p.bias0 = p.biasScale == 0.f ? 0.f : p.bias0;
            p.vmax = p.rec * vm;
        }
        return true;
    }
    DEV void solve(V& v, V& imp, const V& dm, PxQuat q, float elapsed) {
        Vec delta = q.rotate(offset) + dm.bottom - offset;
        V sum = V::Zero();
#pragma unroll
        for (int j = 0; j < 6; j++) {
            auto& r = row[j];
            float err = -r.lin.dot(delta) - r.ang.dot(dm.top) * r.ascale - r.target * elapsed;
            float bias = PxClamp(__fmaf_rn(err, r.biasScale, r.bias0), r.biasMin, r.biasMax);
            float c = r.rec * (bias + r.target);
            float rel = -(v.bottom.dot(r.lin) + v.top.dot(r.ang));
            float f = fminf(r.upper, fmaxf(r.lower, r.applied + (__fmaf_rn(r.vmax, rel, c))));
            float df = f - r.applied;
            r.applied = f;
            sum.top += r.lin * df;
            sum.bottom += r.ang * df;
            v += r.dv * df;
        }
        imp.top += sum.top * im;
        imp.bottom += sum.bottom * ia;
    }
};
struct BaseContact {
    Rigid patch;
    V response[8];
    float minForce;
    DEV bool load(IterativeSolveDataTGS& w, Batch& b, int l) {
        auto& h = w.blockContactHeaders[b.mConstraintBatchIndex];
        auto& f = w.blockFrictionHeaders[b.mConstraintBatchIndex];
        if (!b.bodyANodeIndex[l].isArticulation() || b.bodyBNodeIndex[l].isArticulation() ||
            h.numNormalConstr[l] != 4 || f.numFrictionConstr[l] != 4 || h.restitutionXdt[l] < 0.f)
            return false;
        patch.load(w, b, l);
        minForce = h.minNormalForce[l];
        for (int j = 0; j < 8; j++)
            response[j] = BaseJoint::responseA(w.artiResponse[b.mArticulationResponseIndex + j], l);
        for (int j = 0; j < 4; j++) {
            auto& n = patch.point[j];
            auto& t = patch.friction[j];
            float x = n.resp0 + n.resp1, y = t.resp0 + t.resp1;
            n.resp0 = x > 0.f ? 1.f / (x + h.cfm[l]) : 0.f;
            t.resp0 = y > PX_EPS_REAL ? patch.cb / (y + h.cfm[l]) : 0.f;
        }
        return true;
    }
    DEV float friction(FrictionRow& row, const V& v, const V& dm, Vec dir, float elapsed) {
        float vel = v.top.dot(row.ra) + v.bottom.dot(dir);
        float err = row.error - row.target * elapsed + (row.ra.dot(dm.top) + dir.dot(dm.bottom));
        float tmp = row.applied - (err * patch.fb - row.target) * row.resp0;
        return tmp - vel * row.resp0;
    }
    DEV void solve(V& v, V& imp, const V& dm, float elapsed) {
        V sum = V::Zero();
        float acc = 0.f;
        Vec normal = patch.normal;
        float d = normal.dot(dm.bottom);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            auto& r = patch.point[j];
            float vel = v.top.dot(r.ra) + v.bottom.dot(normal);
            float sep = r.error + (d + dm.top.dot(r.ra) - r.target * elapsed);
            float bias = r.resp0 * PxMin(-patch.maxPenBias, r.bias * sep);
            float f = fminf(r.maxImpulse, r.applied + fmaxf(bias - (vel - r.target) * r.resp0, -r.applied));
            float df = f - r.applied;
            r.applied = f;
            v += response[j] * df;
            sum.top -= normal * df;
            sum.bottom -= r.ra * df;
            acc += f;
        }
        acc = PxMax(acc, minForce);
        patch.broken = 0;
        float s = patch.staticMu * acc, k = patch.dynMu * acc;
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            auto& a = patch.friction[j];
            auto& b = patch.friction[j + 1];
            float f = friction(a, v, dm, patch.tan0, elapsed);
            float g = friction(b, v, dm, patch.tan1, elapsed);
            float m = PxSqrt(f * f + g * g);
            bool clamp = m > s;
            float scale = clamp ? fminf(k, m) / m : 1.f;
            patch.broken |= clamp;
            float x = f * scale - a.applied;
            float y = g * scale - b.applied;
            a.applied = f * scale;
            b.applied = g * scale;
            v += response[4 + j] * x;
            v += response[5 + j] * y;
            sum.top -= patch.tan0 * x;
            sum.top -= patch.tan1 * y;
            sum.bottom -= a.ra * x;
            sum.bottom -= b.ra * y;
        }
        imp.top += sum.top * patch.scales.x;
        imp.bottom += sum.bottom * patch.scales.z;
    }
};
struct Mount {
    BaseJoint joint;
    BaseContact contact;
    bool active;
    unsigned bj, bc, j, c;
    DEV void load(Inputs in, unsigned a) {
        auto& link = in.a->mArticulationLinkBlocks[0];
        active = false;
        if (link.mNbStaticJoints[a] != 1 || link.mNbStaticContacts[a] != 1) return;
        auto& w = in.s->iterativeData;
        bj = link.mStaticJointStartIndex[a];
        bc = link.mStaticContactStartIndex[a];
        auto& x = w.blockConstraintBatch[bj];
        auto& y = w.blockConstraintBatch[bc];
        j = __popc(x.mask & ((1u << a) - 1));
        c = __popc(y.mask & ((1u << a) - 1));
        active = joint.load(w, x, j) && contact.load(w, y, c);
    }
    DEV void store(Inputs in) {
        if (!active) return;
        auto& w = in.s->iterativeData;
        auto& x = w.blockConstraintBatch[bj];
        for (int k = 0; k < 6; k++)
            w.blockJointConstraintRowsCon[x.startConstraintIndex + k].appliedForce[j] = joint.row[k].applied;
        contact.patch.flush(w, w.blockConstraintBatch[bc], c);
    }
    DEV V step(V v, V& imp, const V& dm, PxQuat q, float elapsed) {
        auto old = v;
        joint.solve(v, imp, dm, q, elapsed);
        contact.solve(v, imp, dm, elapsed);
        return v - old;
    }
};
