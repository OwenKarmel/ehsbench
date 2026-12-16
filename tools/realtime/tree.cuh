// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
// One warp loads a fixed-base tree. The dependency chains inside each
// joint solve run in the same order as the SDK's one-thread traversal.
struct Couple {
    unsigned linkA, linkB;
    float gear, offset, natural, damping, recip;
};
constexpr int treeSize = 32;
struct FixedTree {
    Dof d[treeSize];
    Link l[treeSize];
    unsigned movingMask;
    unsigned n, count, parent[treeSize], first[treeSize], last[treeSize], joint[treeSize], path[treeSize];
    float st[treeSize], speed[treeSize];
    V start[treeSize], root;
    PxSpatialMatrix response[treeSize];
    Couple pair[treeSize];
    static constexpr unsigned maxStatic = 32, maxPatches = 256;
    unsigned contacts[treeSize], offset[treeSize], batch[maxStatic];
    bool front[maxStatic];
    // Divide one shared buffer according to the current island. Reserve
    // compact table contacts first. Link contacts use the remaining
    // space and spill to disjoint device rows when the space runs out.
    static constexpr unsigned bytes = 44544;
    alignas(16) char storage[bytes];
    unsigned cached, localSize;
    Grasp* staticSpill;
    DEV void reserve(Grasp* spill, unsigned walls) {
        static_assert(alignof(Grasp) <= 16 && sizeof(Grasp) % alignof(Surface) == 0);
        staticSpill = spill;
        localSize = min(walls, unsigned(bytes / sizeof(Surface)));
        cached = (bytes - localSize * sizeof(Surface)) / sizeof(Grasp);
    }
    DEV Grasp& patch(unsigned i) { return reinterpret_cast<Grasp*>(storage)[i]; }
    DEV Grasp& contactRow(unsigned i) { return i < cached ? patch(i) : staticSpill[i]; }
    unsigned staticCount;
    DEV void loadContacts(Inputs in) {
        unsigned j = threadIdx.x % 32;
        auto& w = in.s->iterativeData;
        unsigned count = j < n ? in.a->mArticulationLinkBlocks[j].mNbStaticContacts[0] : 0;
        unsigned end = count;
        for (int delta = 1; delta < 32; delta *= 2) {
            unsigned inc = __shfl_up_sync(FULL_MASK, end, delta);
            if (j >= delta) end += inc;
        }
        offset[j] = end - count;
        contacts[j] = count;
        if (count) {
            auto start = in.a->mArticulationLinkBlocks[j].mStaticContactStartIndex[0];
            for (unsigned k = 0; k < count; ++k) batch[end - count + k] = start + k;
        }
        unsigned total = __shfl_sync(FULL_MASK, end, 31);
        if (!j) staticCount = total;
        __syncwarp();
        if (j < total) {
            auto& b = w.blockConstraintBatch[batch[j]];
            front[j] = b.bodyANodeIndex[0].isArticulation();
            contactRow(j).load(w, b, 0);
        }
        __syncwarp();
    }
    __device__ __noinline__ void contact(unsigned j, float elapsed, V& dv, V old) {
        V v = old;
        V sum = l[j].imp;
        for (unsigned c = 0; c < contacts[j]; ++c) {
            unsigned id = offset[j] + c;
            bool a = front[id];
            V v0 = a ? v : V::Zero(), v1 = a ? V::Zero() : v;
            V x = a ? l[j].dm : V::Zero(), y = a ? V::Zero() : l[j].dm;
            V i0 = V::Zero(), i1 = V::Zero();
            contactRow(id).step(v0, v1, x, y, elapsed, i0, i1, 1.f, 1.f);
            sum += a ? i0 : i1;
            v = a ? v0 : v1;
        }
        l[j].imp = sum;
        dv += v - old;
    }
    DEV void load(const Art& a, float dt) {
        unsigned j = threadIdx.x % 32;
        const auto& body = a.mArticulationBlocks[0];
        if (!j) {
            root = loadSpatialVector(body.mRootDeferredZ, 0);
            n = body.mNumLinks[0];
            count = body.mNumMimicJoints[0];
        }
        if (j < body.mNumLinks[0]) {
            auto& b = a.mArticulationLinkBlocks[j];
            l[j].load(b, 0);
            parent[j] = b.mParents[0];
            first[j] = b.mChildrenOffset[0];
            last[j] = b.mNumChildren[0] ? first[j] + b.mNumChildren[0] - 1 : 0;
            joint[j] = j && b.mDofs[0] ? b.mJointOffset[0] : ~0u;
            path[j] = unsigned(a.mPathToRootBitFieldBlocks[j].bitField[0]) & ~1u;
            loadSpatialMatrix(b.mSpatialResponseMatrix, 0, response[j]);
            if (joint[j] != ~0u) {
                auto& q = a.mArticulationDofBlocks[joint[j]];
                d[j].load(q, 0, dt);
                st[j] = q.mDeferredQstZ[0];
            }
        }
        auto mask = __ballot_sync(FULL_MASK, j < body.mNumLinks[0] && joint[j] != ~0u);
        if (!j) movingMask = mask;
        if (j < body.mNumMimicJoints[0]) {
            auto& v = a.mArticulationMimicJointBlocks[j];
            pair[j] = {v.mLinkA[0],
                       v.mLinkB[0],
                       v.mGearRatio[0],
                       v.mOffset[0],
                       v.mNaturalFrequency[0],
                       v.mDampingRatio[0],
                       v.mInternalData.recipEffectiveInertia[0]};
        }
        __syncwarp();
    }
    // Save deferred joint forces once. With zero partitions, forces
    // stay deferred through mimic and internal constraints. Otherwise
    // they are flushed before computing velocities for partition zero.
    DEV void gravity(Inputs in) {
        const auto& b = in.a->articulations[0];
        const float dt = in.s->stepDt;
        for (int j = n - 1; j > 0; --j) {
            V z = b.zAForces[j] * dt + l[j].imp;
            if (joint[j] != ~0u) {
                auto& q = d[j];
                q.extvel = b.jointForce[joint[j]] * dt - q.motion.innerProduct(z);
                z += q.IsInvD * q.extvel;
            }
            if (parent[j]) l[parent[j]].imp += translate(l[j].rw, z);
        }
    }
    DEV void prepare(unsigned j) {
        if (j < n && joint[j] != ~0u) {
            auto& q = d[j];
            q.posBias = q.row1.innerProduct(l[j].dm) - q.row0.innerProduct(l[parent[j]].dm);
        }
    }
    // PhysX rounds the matrix product before adding this velocity
    // in the mimic solver. The flush below uses a fused multiply-add.
    DEV V down(unsigned chain, V v, float& out) {
#pragma unroll 2
        while (chain) {
            unsigned j = __ffs(chain) - 1;
            auto& q = d[j];
            v = translate(-l[j].rw, v);
            if (joint[j] != ~0u) {
                out = q.inv * (st[j] - q.Is.innerProduct(v));
                v += V::Zero() + q.motion * out;
            }
            chain &= chain - 1;
        }
        return v;
    }
    DEV V up(unsigned chain, V z, float f) {
#pragma unroll 2
        while (chain) {
            unsigned j = 31 - __clz(chain);
            auto& q = d[j];
            l[j].si += z;
            if (joint[j] != ~0u) {
                float t = f - q.motion.innerProduct(z);
                st[j] += t;
                z += q.IsInvD * t;
            }
            z = translate(l[j].rw, z);
            f = 0.f;
            chain ^= 1u << j;
        }
        return z;
    }
    // Unroll a common stem of seven consecutive moving links. The two
    // path masks and the moving mask must contain every link in the
    // stem. Shorter, fixed or branching paths use the normal traversal.
    static constexpr int stemLength = 7;
    DEV V prefixDown(float& out) {
        V v = V::Zero();
#pragma unroll
        for (int j = 1; j <= stemLength; ++j) {
            auto& q = d[j];
            v = translate(-l[j].rw, v);
            out = q.inv * (st[j] - q.Is.innerProduct(v));
            v += V::Zero() + q.motion * out;
        }
        return v;
    }
    DEV V prefixUp(V z, float f) {
#pragma unroll
        for (int j = stemLength; j >= 1; --j) {
            auto& q = d[j];
            l[j].si += z;
            float t = f - q.motion.innerProduct(z);
            st[j] += t;
            z += q.IsInvD * t;
            z = translate(l[j].rw, z);
            f = 0.f;
        }
        return z;
    }
    DEV void mimic(float bias, float dt, float invDt) {
        for (unsigned j = 0; j < count; ++j) {
            const auto& p = pair[j];
            const auto& a = d[p.linkA];
            const auto& b = d[p.linkB];
            unsigned x = path[p.linkA], y = path[p.linkB], common = x & y;
            float s = 0;
            constexpr unsigned stem = (2u << stemLength) - 2u;
            bool fast = (common & movingMask & stem) == stem;
            unsigned rest = fast ? common & ~stem : common;
            V v = fast ? prefixDown(s) : V::Zero();
            v = down(rest, v, s);
            float sa = s, sb = s;
            down(x & ~common, v, sa);
            down(y & ~common, v, sb);
            float ja = 0, jb = 0;
            computeMimicJointImpulses(bias, dt, invDt, a.q, b.q, a.dq + sa, b.dq + sb, p.gear, p.offset, p.natural,
                                      p.damping, p.recip, false, ja, jb);
            auto za = up(x & ~common, V::Zero(), ja);
            auto zb = up(y & ~common, V::Zero(), jb);
            float f = 0.f;
            if (common == x) f += ja;
            if (common == y) f += jb;
            V z = up(rest, za + zb, f);
            // The coupled joint's force enters only at the first
            // visited link, which may be above the unrolled range.
            if (fast) z = prefixUp(z, rest ? 0.f : f);
            root += z;
        }
    }
    // Reverse-order, depth-first traversal. A sibling sees the response
    // to all previously visited children of this parent.
    DEV void internal(float elapsed, float bias, float dt, float invDt) {
        V dv = V::Zero();
        start[0] = l[0].imp = V::Zero();
        unsigned j = last[0];
        while (j) {
            unsigned p = parent[j];
            V v = translate(-l[j].rw, dv);
            V impulse = V::Zero();
            V child;
            if (joint[j] != ~0u) {
                auto& q = d[j];
                float del = q.inv * (st[j] - q.Is.innerProduct(v));
                v += V::Zero() + q.motion * del;
                start[j] = v;
                child = v + l[j].v;
                float f = q.driveStep<true>(dv + l[p].v, child, elapsed, dt, invDt, bias);
                child += q.deltaB * (-f);
                v += q.deltaB * (-f);
                l[p].imp += q.row0 * f;
                impulse -= q.row1 * f;
            } else {
                start[j] = v;
                child = v + l[j].v;
            }
            l[j].internal = l[j].imp = impulse;
            if (contacts[j]) contact(j, elapsed, v, child);
            dv = v;
            if (last[j]) {
                j = last[j];
                continue;
            }
            while (j) {
                V z = l[j].imp;
                l[j].si = l[j].si + z - l[j].internal;
                if (joint[j] != ~0u) {
                    auto& q = d[j];
                    float f = 0.f - q.motion.innerProduct(z);
                    st[j] += f;
                    z += q.IsInvD * f;
                }
                p = parent[j];
                l[p].imp += translate(l[j].rw, z);
                if (first[p] != j) {
                    --j;
                    dv = start[p] + response[p] * (-l[p].imp);
                    break;
                }
                j = p;
            }
        }
        root += l[0].imp;
    }
    DEV void flush() {
        l[0].scratch = V::Zero();
        l[0].cf += -root;
#pragma unroll 2
        for (int j = 1; j < n; ++j) {
            V dv = translate(-l[j].rw, l[parent[j]].scratch);
            if (joint[j] != ~0u) {
                auto& q = d[j];
                float v = q.inv * (st[j] - q.Is.innerProduct(dv));
                dv += q.motion * v;
                speed[j] = v;
                st[j] = 0.f;
            }
            l[j].scratch = dv;
        }
    }
    DEV void integrate(unsigned j, float dt) {
        if (j && j < n) {
            auto& b = l[j];
            b.cf += b.scratch;
            b.sv += b.scratch;
            b.v += b.scratch;
            b.dm += b.v * dt;
            b.pm += b.v * dt;
            if (joint[j] != ~0u) {
                auto& q = d[j];
                q.dq += speed[j];
                q.q += q.dq * dt;
            }
        }
    }
    DEV void store(const Art& a) {
        unsigned j = threadIdx.x % 32;
        if (!j) {
            auto& b = a.mArticulationBlocks[0];
            storeSpatialVector(b.mRootDeferredZ, root, 0);
            storeSpatialVector(b.mCommonLinkDeltaVelocity, V::Zero(), 0);
            b.mStateDirty[0] = 0;
        }
        if (j < n) {
            l[j].store(a.mArticulationLinkBlocks[j], 0);
            if (joint[j] != ~0u) {
                auto& q = a.mArticulationDofBlocks[joint[j]];
                d[j].store(q, 0);
                q.mDeferredQstZ[0] = st[j];
            }
        }
    }
};
