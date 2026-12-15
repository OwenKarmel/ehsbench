// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// A serial tree with optional terminal siblings. The link table supplies
// parent indices, fixed links and joint offsets, including any fixed adapter.
constexpr unsigned maxLinks = 14;
// Constraint updates follow internalConstraints2.cu and forwardDynamic2.cu.

using LinkBlock = PxgArticulationBlockLinkData;
using JointBlock = PxgArticulationBlockDofData;
struct Dof {
    V motion, Is, IsInvD, row0, row1, deltaA, deltaB;
    float inv, posBias;
    float maxVel, maxDrive, recip, response, fricS, fricD, visc, maxFriction;
    float errorL, errorH, lo, hi, drive, friction;
    float q, dq, extvel;
    Dy::ArticulationImplicitDriveDesc desc;
    DEV void load(JointBlock& d, unsigned i, float dt) {
        motion = loadSpatialVector(d.mWorldMotionMatrix, i);
        Is = loadSpatialVector(d.mIsW, i);
        IsInvD = loadSpatialVector(d.mIsInvDW, i);
        inv = d.mInvStIsT_x[i];
        auto& c = d.mConstraintData;
        row0 = loadSpatialVector(c.mRow0, i);
        row1 = loadSpatialVector(c.mRow1, i);
        deltaA = loadSpatialVector(c.mDeltaVA, i);
        deltaB = loadSpatialVector(c.mDeltaVB, i);
        maxVel = c.mMaxJointVelocity[i];
        maxDrive = c.mConstraintMaxImpulse[i];
        recip = c.mRecipResponse[i];
        response = c.mResponse[i];
        fricS = c.mStaticFrictionEffort[i] * dt;
        fricD = c.mDynamicFrictionEffort[i] * dt;
        visc = c.mViscousFrictionCoefficient[i] * dt;
        maxFriction = c.mMaxDeprecatedFrictionForce[i];
        auto e = c.mLimitError_LowX_highY[i];
        errorL = e.x;
        errorH = e.y;
        lo = c.mLowImpulse[i];
        hi = c.mHighImpulse[i];
        drive = c.mDriveImpulse[i];
        friction = c.mAccumulatedFrictionImpulse[i];
        desc = c.getImplicitDriveDesc(i);
        q = d.mJointPositions[i];
        dq = d.mJointVelocities[i];
    }
    DEV void store(JointBlock& d, unsigned i) const {
        auto& c = d.mConstraintData;
        c.mLowImpulse[i] = lo;
        c.mHighImpulse[i] = hi;
        c.mDriveImpulse[i] = drive;
        c.mAccumulatedFrictionImpulse[i] = friction;
        d.mJointPositions[i] = q;
        d.mJointVelocities[i] = dq;
    }
    template <bool simple> DEV float driveStep(V parent, V child, float elapsed, float dt, float idt, float bias) {
        float v = row1.innerProduct(child) - row0.innerProduct(parent);
        float p = posBias;
        float ff = 0.f;
        // In PhysX the legacy friction model runs before the drive. The
        // static/dynamic/viscous model runs after the drive.
        const bool legacy = fricS == 0.f && visc == 0.f;
        if (!simple && legacy) {
            ff = PxClamp(-v * recip + 0.f, -maxFriction, maxFriction);
            friction = ff;
            v += ff * response;
        }
        float unclamped = computeDriveImpulse(drive, v, p, elapsed, desc);
        float f = PxClamp(unclamped, -maxDrive, maxDrive);
        float df = f - drive;
        drive = f;
        v += df * response;
        if (!simple && !legacy) {
            ff = computeFrictionImpulse(0.f - v * recip, fricS, fricD, visc, v);
            friction += ff;
            v += ff * response;
        }
        float fl = computeLimitImpulse(dt, idt, false, response, recip, bias, errorL, errorH, p, lo, hi, v);
        float fv = 0.f;
        if (PxAbs(v) > maxVel) fv = (PxClamp(v, -maxVel, maxVel) - v) * recip;
        return ff + df + fl + fv;
    }
};
struct Link {
    Vec rw;
    V v, dm, pm, sv, si, internal, cf, scratch;
    V extacc;
    V imp;
    DEV void load(LinkBlock& b, unsigned i) {
        rw = Vec(b.mRw_x[i], b.mRw_y[i], b.mRw_z[i]);
        v = loadSpatialVector(b.mMotionVelocity, i);
        dm = loadSpatialVector(b.mDeltaMotion, i);
        pm = loadSpatialVector(b.mPosMotionVelocity, i);
        sv = loadSpatialVector(b.mSolverSpatialDeltaVel, i);
        si = loadSpatialVector(b.mSolverSpatialImpulse, i);
        internal = loadSpatialVector(b.mSolverSpatialInternalConstraintImpulse, i);
        cf = loadSpatialVector(b.mConstraintForces, i);
        scratch = loadSpatialVector(b.mScratchDeltaV, i);
        imp = V::Zero();
    }
    DEV void store(LinkBlock& b, unsigned i) const {
        storeSpatialVector(b.mMotionVelocity, v, i);
        storeSpatialVector(b.mDeltaMotion, dm, i);
        storeSpatialVector(b.mPosMotionVelocity, pm, i);
        storeSpatialVector(b.mSolverSpatialDeltaVel, sv, i);
        storeSpatialVector(b.mSolverSpatialImpulse, si, i);
        storeSpatialVector(b.mSolverSpatialInternalConstraintImpulse, internal, i);
        storeSpatialVector(b.mConstraintForces, cf, i);
        storeSpatialVector(b.mScratchDeltaV, scratch, i);
    }
};
DEV V translate(const Vec& v, const V& x) {
    return Dy::FeatherstoneArticulation::translateSpatialVector(v, x);
}
struct Arm {
    unsigned n, branch, joint[maxLinks];
    DEV unsigned parentOf(unsigned j) const { return min(j-1, branch); }
    DEV unsigned dofOf(unsigned j) const { return joint[j]; }
    Link l[maxLinks];
    // Slot j-1 belongs to link j. Leave a hole for fixed links so the
    // serial solve does not have a dependent load for each joint.
    Dof d[maxLinks-1];
    PxTransform pose;
    PxQuat prev, delta;
    Dy::SpatialMatrix inertia;
    PxSpatialMatrix hand;
    V rootExt;
    unsigned contacts[maxLinks], joints;
    bool simple;
    DEV void load(Inputs in, unsigned a) {
        unsigned i = threadIdx.x % 32;
        auto& ac = *in.a->mArticulationBlocks;
        auto* tree = in.a->mArticulationLinkBlocks;
        if (!i) {
            n = ac.mNumLinks[a];
            branch = tree[n-1].mParents[a];
        }
        __syncwarp();
        if (i && i < n) joint[i] = tree[i].mDofs[a] ? tree[i].mJointOffset[a] : ~0u;
        if (i && i < n && joint[i] != ~0u) d[i-1].load(in.a->mArticulationDofBlocks[joint[i]], a, in.s->stepDt);
        auto* links = in.a->mArticulationLinkBlocks;
        if (i < n) {
            l[i].load(links[i], a);
            contacts[i] = links[i].mNbStaticContacts[a];
        }
        // The drive-only path is safe only when legacy friction clamps
        // to zero, the other model is inactive, and the non-root links
        // have no static contacts. Dynamic contacts are still solved.
        bool slow = false;
        if (i && i < n) {
            slow = contacts[i] != 0;
            if (joint[i] != ~0u) {
                const auto& q = d[i-1];
                slow |= q.fricS != 0.f || q.visc != 0.f || q.maxFriction != 0.f || q.friction != 0.f;
            }
        }
        const bool generic = __any_sync(0xffffffffu, slow);
        if (!i) {
            simple = !generic;
            joints = links->mNbStaticJoints[a];
            loadSpatialMatrix(ac.mInvSpatialArticulatedInertia, a, inertia);
            loadSpatialMatrix(links[branch].mSpatialResponseMatrix, a, hand);
            pose = loadSpatialTransform(links->mAccumulatedPose, a);
            prev = loadSpatialTransform(links->mPreTransform, a).q;
            delta = loadQuat(links->mDeltaQ, a);
        }
        __syncwarp();
    }
    DEV void store(Inputs in, unsigned a) {
        __syncwarp();
        unsigned i = threadIdx.x % 32;
        auto* links = in.a->mArticulationLinkBlocks;
        if (i && i < n && joint[i] != ~0u) d[i-1].store(in.a->mArticulationDofBlocks[joint[i]], a);
        if (i < n) l[i].store(links[i], a);
        if (!i) {
            storeSpatialTransform(links->mAccumulatedPose, a, pose);
            links->mDeltaQ[a] = make_float4(delta.x, delta.y, delta.z, delta.w);
        }
    }
    DEV V up(unsigned j, V imp, float force, float& st) {
        if (joint[j] != ~0u) {
            auto& q = d[j-1];
            st = force - q.motion.innerProduct(imp);
            imp += q.IsInvD * st;
        }
        return translate(l[j].rw, imp);
    }
    DEV V down(unsigned j, V p, float st, float& vel) {
        V y = translate(-l[j].rw, p);
        if (joint[j] != ~0u) {
            auto& q = d[j-1];
            vel = q.inv * (st - q.Is.innerProduct(y));
            y += q.motion * vel;
        }
        return y;
    }
    // The spatial inertia, force inputs and motion axes are constant
    // throughout a TGS solve. Compute the increment once and still apply
    // it, with normal float rounding, in every position iteration.
    DEV void gravity(Inputs in, unsigned a) {
        const auto& b = in.a->articulations[a];
        const float dt = in.s->stepDt;
        const auto* z = b.zAForces;
        const auto* f = b.jointForce;

#pragma unroll 2
        for (int j = n-1; j > 0; --j) {
            V imp = z[j] * dt + l[j].imp;
            float st = 0.f;
            auto y = up(j, imp, joint[j] != ~0u ? f[dofOf(j)] * dt : 0.f, st);
            if (joint[j] != ~0u) d[j-1].extvel = st;
            l[parentOf(j)].imp += y;
        }
        rootExt = -(z[0] * dt + l[0].imp);
        l[0].extacc = inertia * rootExt;
        for (int j = 1; j < n; j++) {
            float v = 0;
            float st = joint[j] == ~0u ? 0.f : d[j-1].extvel;
            l[j].extacc = down(j, l[parentOf(j)].extacc, st, v);
            if (joint[j] != ~0u) d[j-1].extvel = v;
        }
    }
    DEV void external(unsigned t) {
        if (t < n) {
            auto& k = l[t];
            k.v += k.extacc;
            k.sv += k.extacc;
            k.cf += t ? k.extacc : rootExt;
            k.imp = V::Zero();
            if (t && joint[t] != ~0u) {
                auto& q = d[t-1];
                // Delta motion is unchanged until integrate(). Evaluate
                // these independent dot products across the warp.
                q.posBias = q.row1.innerProduct(k.dm) - q.row0.innerProduct(l[parentOf(t)].dm);
                q.dq += q.extvel;
            }
        }
    }
};

#include "mount.cuh"

struct ArmSolver : Arm {
    Mount mount;
    float st[maxLinks];
    __device__ __noinline__ void ext(Inputs in, unsigned a, int j, V& child, V& imp, V& dv, float elapsed,
                                     unsigned nj = 0) {
        auto& link = in.a->mArticulationLinkBlocks[j];
        storeSpatialVector(link.mDeltaMotion, l[j].dm, a);
        if (!j) link.mDeltaQ[a] = make_float4(delta.x, delta.y, delta.z, delta.w);
        solveStaticConstraints(in.a, link, in.s, child, imp, dv, a, true, -FLT_MAX, elapsed, j, nj, 0.f);
    }
    template <bool coupled, bool fast>
    DEV V constraint(Inputs in, unsigned a, unsigned j, V dvParent, float elapsed, unsigned p) {
        V par = dvParent + l[p].v;
        V dv = translate(-l[j].rw, dvParent);
        V imp = V::Zero();
        if (joint[j] != ~0u) {
            auto& q = d[j-1];
            float del = q.inv * ((coupled ? st[j] : 0.f) - q.Is.innerProduct(dv));
            dv = dv + (V::Zero() + q.motion * del);
            V child = dv + l[j].v;
            float df = q.driveStep<fast>(par, child, elapsed, in.s->stepDt, in.invDt, in.bias);
            dv += q.deltaB * (-df);
            child += q.deltaB * (-df);
            l[p].imp += q.row0 * df;
            imp -= q.row1 * df;
            l[j].internal = imp;
            if (!fast && contacts[j]) ext(in, a, j, child, imp, dv, elapsed);
        } else {
            V child = dv + l[j].v;
            l[j].internal = imp;
            if (!fast && contacts[j]) ext(in, a, j, child, imp, dv, elapsed);
        }
        l[j].imp = imp;
        return dv;
    }
    template <bool coupled> DEV void back(int j) {
        auto sum = l[j].imp;
        l[j].si = l[j].si + sum - l[j].internal;
        float z = 0;
        V propagated = up(j, sum, 0.f, z);
        l[parentOf(j)].imp += propagated;
        st[j] = coupled ? st[j] + z : z;
    }
    // Accumulate the arm's part of the dynamic contact impulses separately
    // from internal constraints, in descending link order as in PhysX.
    DEV V defer() {
        // Fold siblings into their parent, then carry the running impulse
        // up the chain in registers. The order of the adds matters.
        V leaf = l[branch].imp;
#pragma unroll 2
        for (int j = n-1; j > int(branch); --j) {
            auto& k = l[j];
            k.si += k.imp;
            float z = 0.f;
            leaf += up(j, k.imp, 0.f, z);
            st[j] = z;
            k.imp = V::Zero();
        }
#pragma unroll 2
        for (int j = branch; j > 0; --j) {
            auto& k = l[j];
            k.si += leaf;
            float z = 0.f;
            leaf = l[j-1].imp + up(j, leaf, 0.f, z);
            st[j] = z;
            k.imp = V::Zero();
        }
        V deferred = leaf;
        l[0].imp = V::Zero();
        return deferred;
    }
    template <bool coupled, bool fast> DEV void internal(Inputs in, unsigned a, float elapsed) {
        V root = coupled ? defer() : V::Zero();
        V dv = coupled ? inertia * -root : V::Zero();
        if (mount.active) {
            dv += mount.step(l[0].v + dv, l[0].imp, l[0].dm, delta, elapsed);
        } else if (joints || contacts[0]) {
            auto child = l[0].v + dv;
            ext(in, a, 0, child, l[0].imp, dv, elapsed, joints);
        }

        // A small unroll lets the next joint load while the previous
        // link's impulse is being updated.
#pragma unroll 2
        for (int i = 1; i <= branch; i++) dv = constraint<coupled, fast>(in, a, i, dv, elapsed, i-1);
        // PhysX traverses the children in reverse order with a stack.
        // Recompute the wrist response after each sibling.
        V base = dv;

#pragma unroll 2
        for (int k = n-1; k > int(branch); k--) {
            constraint<coupled, fast>(in, a, k, dv, elapsed, branch);
            back<coupled>(k);
            dv = base + hand * (-l[branch].imp);
        }

        V sum = l[branch].imp;
#pragma unroll 2
        for (int j = branch; j > 0; --j) {
            l[j].si = l[j].si + sum - l[j].internal;
            float z = 0;
            sum = l[j-1].imp + up(j, sum, 0.f, z);
            st[j] = coupled ? st[j] + z : z;
        }
        l[0].imp = sum;
        if (coupled) l[0].imp += root;
    }

    float newVelocity[maxLinks];
    DEV void propagate() {
        V root = -l[0].imp;
        V dv = inertia * root;
        l[0].scratch = dv;
#pragma unroll 2
        for (int j = 1; j <= branch; j++) dv = l[j].scratch = down(j, dv, st[j], newVelocity[j]);
        for (int j = branch+1; j < n; j++) l[j].scratch = down(j, dv, st[j], newVelocity[j]);
    }
    DEV void integrate(unsigned j, float dt, unsigned a) {
        auto& k = l[j];
        auto dv = k.scratch;
        k.sv += dv;
        k.v += dv;
        k.cf += j ? dv : -k.imp;
        if (j) {
            V motion = k.v * dt;
            k.pm += motion;
            k.dm += motion;
            if (joint[j] != ~0u) {
                auto& q = d[j-1];
                q.dq += newVelocity[j];
                q.q += q.dq * dt;
            }
        } else {
            V motion = k.v;
            motion.top.x = __fmul_rn(motion.top.x, dt);
            motion.top.y = __fmul_rn(motion.top.y, dt);
            motion.top.z = __fmul_rn(motion.top.z, dt);
            k.pm.top += motion.top;
            k.dm.top += motion.top;
            // Keep the linear terms fused even when all three updates share
            // the same velocity. The angular increment above rounds once.
            for (int i = 0; i < 3; ++i) {
                k.pm.bottom[i] = __fmaf_rn(motion.bottom[i], dt, k.pm.bottom[i]);
                k.dm.bottom[i] = __fmaf_rn(motion.bottom[i], dt, k.dm.bottom[i]);
                pose.p[i] = __fmaf_rn(motion.bottom[i], dt, pose.p[i]);
            }
            // Match the FMA chosen by the SDK for the quaternion product
            // in updateRootBody. A one-ulp change here feeds the base joint.
            const PxQuat r = PxExp(motion.top);
            const PxQuat q = pose.q;
            PxQuat next = r * q;
            next.y = __fmul_rn(r.w, q.y) + q.w * r.y + r.z * q.x - q.z * r.x;
            pose.q = next.getNormalized();
            delta = pose.q * prev.getConjugate();
            if (delta.w < 0.f) delta = -delta;
        }
    }
};
// Work through the arm independently while there are no inter-body
// constraints involving it. The last stock iteration propagates all
// child poses from the updated joint positions.
DEV void solveArm(Inputs in, unsigned a) {
    extern __shared__ __align__(16) char buff[];
    ArmSolver& arm = *reinterpret_cast<ArmSolver*>(buff);
    unsigned t = threadIdx.x;
    if (t >= 32) return;
    arm.load(in, a);
    if (!t) {
        arm.gravity(in, a);
        arm.mount.load(in, a);
    }
    __syncwarp();
    float dt = in.s->stepDt;
    float elapsed = dt;
    for (int j = 0; j < in.loops; j++) {
        arm.external(t);
        __syncwarp();
        if (!t) {
            if (arm.simple) arm.internal<false, true>(in, a, elapsed);
            else arm.internal<false, false>(in, a, elapsed);
            arm.propagate();
        }
        __syncwarp();
        if (t < arm.n) arm.integrate(t, dt, a);
        __syncwarp();
        elapsed += dt;
    }
    if (!t) arm.mount.store(in);
    arm.store(in, a);
}
