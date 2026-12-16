// Differential checks of mimic joints, packed batch offsets and rigid velocities.
// Both joint traversals start from fresh copies of the same tree and impulses.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../tools/realtime/solver.cu"

namespace tree_check {
constexpr unsigned cases = 4096;
struct Sample {
    float values[6 + 7 * treeSize];
};

struct Random {
    unsigned value;
    DEV float scalar() {
        value = value * 1664525u + 1013904223u;
        return (float(value >> 8) * 0x1p-24f - 0.5f) * 0.4f;
    }
    DEV Vec vec() {
        float x = scalar(), y = scalar(), z = scalar();
        return Vec(x, y, z);
    }
    DEV V spatial() {
        auto v = vec();
        return V(v, vec());
    }
};

DEV void writeVector(float* p, V v) {
    p[0] = v.top.x; p[1] = v.top.y; p[2] = v.top.z;
    p[3] = v.bottom.x; p[4] = v.bottom.y; p[5] = v.bottom.z;
}

__global__ void comparePaths(Sample* result, bool unroll) {
    extern __shared__ __align__(16) char memory[];
    auto& tree = *reinterpret_cast<FixedTree*>(memory);
    unsigned trial = blockIdx.x;
    Random rng{trial + 137};
    // Two arms of up to four links descend from a common chain. Some
    // pairs include the ancestor itself, and some paths have fixed links.
    unsigned common = 1 + (trial % 23);
    unsigned a = common + 1, b = common + 5;
    tree.n = common + 9;
    tree.count = 5;
    tree.movingMask = 0;
    tree.root = rng.spatial();
    for (unsigned j = 0; j < tree.n; ++j) {
        auto& q = tree.d[j];
        auto& l = tree.l[j];
        unsigned parent = j == b ? common : j - 1;
        tree.path[j] = j ? tree.path[parent] | (1u << j) : 0;
        bool moving = j && !(trial % 4 == 0 && j < common && j == (trial % 7) + 1);
        tree.joint[j] = moving ? j - 1 : ~0u;
        if (moving && unroll) tree.movingMask |= 1u << j;
        l.rw = rng.vec();
        l.si = rng.spatial();
        q.motion = rng.spatial();
        q.Is = rng.spatial();
        q.IsInvD = rng.spatial();
        q.inv = 0.4f + rng.scalar();
        q.q = rng.scalar();
        q.dq = rng.scalar();
        tree.st[j] = rng.scalar();
    }
    for (unsigned j = 0; j < tree.count; ++j) {
        unsigned x = j == 0 ? common : a + j - 1;
        unsigned y = j == 1 ? common : b + (j % 4);
        tree.pair[j] = {x, y, j & 1 ? -1.f : 1.f, rng.scalar(), j & 2 ? 50.f : 0.f, 0.7f, 0.3f};
    }
    tree.mimic(0.7f, 1.f / 3840.f, 3840.f);
    float* output = result[trial].values;
    writeVector(output, tree.root);
    for (unsigned j = 0; j < tree.n; ++j) {
        output[6 + j * 7] = tree.st[j];
        writeVector(output + 7 + j * 7, tree.l[j].si);
    }
}


// One scan for every legal batch count, plus mixed widths, over-capacity
// input and malformed batches on both sides of warp boundaries.
constexpr unsigned scans = 5 * (maxPairs + 1);
__global__ void checkScan(unsigned* errors) {
    __shared__ unsigned offsets[maxPairs + 1];
    unsigned batches = blockIdx.x % (maxPairs + 1);
    unsigned kind = blockIdx.x / (maxPairs + 1);
    auto width = [&](unsigned i) {
        if (kind == 0) return 1u;
        if (kind == 1) return (i * 17 + batches) % 32 + 1;
        if (kind == 2) return 32u;
        if (i == batches / 2) return kind == 3 ? 0u : 33u;
        return 1u;
    };
    pairOffsets(offsets, batches, width(threadIdx.x));
    if (threadIdx.x) return;
    unsigned ref = 0;
    if (offsets[0] != 0) atomicAdd(errors, 1u);
    for (unsigned i = 0; i < batches; ++i) {
        unsigned n = width(i);
        if (!n || n > 32 || ref + n > maxPairs) {
            if (offsets[batches] <= maxPairs) atomicAdd(errors, 1u);
            return;
        }
        ref += n;
        if (offsets[i + 1] != ref) atomicAdd(errors, 1u);
    }
}

struct AverageCase {
    Core core;
    PxgIslandContext island;
    PxgSolverReferences refs[maxSlabs];
};

// Remap a different subset of slots on every trial. In particular a lane
// can contribute two deltas, one delta or none at all.
__global__ void checkAverage(AverageCase* data, Shared* shared, unsigned* errors) {
    extern __shared__ __align__(16) char memory[];
    auto& tree = *reinterpret_cast<Branch*>(memory);
    unsigned lane = threadIdx.x, trial = blockIdx.x;
    unsigned count = trial % maxSlabs + 1;
    auto& item = data[trial];
    if (!lane) {
        item.core.islandContextPool = &item.island;
        item.core.numSolverBodies = 2;
        item.core.numSlabs = count;
        item.core.solverBodyReferences = item.refs;
        item.island.mBodyStartIndex = 1;
        Random rng{trial + 341};
        tree.body[1].v = rng.vec();
        tree.body[1].w = rng.vec();
        tree.mask[1] = 0;
        for (unsigned i = 0; i < count; ++i) {
            bool valid = (i * 13 + trial) % 7 != 0;
            item.refs[i].mRemappedBodyIndex = valid ? i : ~0u;
            if (valid && (i + trial) % 3 && trial % 11) tree.mask[1] |= 1ull << i;
            unsigned slot = (i * 211 + trial) % maxRows;
            tree.outputSlot[1][i] = slot;
            tree.carried[slot] = {rng.vec(), rng.vec()};
        }
    }
    __syncwarp();
    Velocity expected;
    if (!lane) {
        Velocity sums[32];
        for (auto& x : sums) x = {Vec(0.f), Vec(0.f)};
        unsigned active = 0;
        for (unsigned i = 0; i < count; ++i) {
            if (item.refs[i].mRemappedBodyIndex != ~0u)
                sums[i % 32] += tree.carried[tree.outputSlot[1][i]] - tree.body[1];
            active += (tree.mask[1] >> i) & 1;
        }
        for (unsigned radius = 16; radius; radius /= 2)
            for (unsigned j = 0; j < radius; ++j) sums[j] += sums[j + radius];
        expected = tree.body[1];
        expected += sums[0] * (1.f / float(active ? active : 1u));
    }
    __syncwarp();
    Inputs in{};
    in.d = &item.core;
    in.s = shared;
    tree.average(in, lane, 0, ~0u, 0.f, false, false);
    if (!lane && (!(tree.body[1].v - expected.v).isZero() || !(tree.body[1].w - expected.w).isZero()))
        atomicAdd(errors + 1, 1u);
}

void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(error));
    std::exit(2);
}
} // namespace tree_check

int main() {
    using namespace tree_check;
    Sample* gpu;
    check(cudaMalloc(&gpu, cases * sizeof(Sample)));
    check(cudaFuncSetAttribute(comparePaths, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(FixedTree)));
    std::vector<Sample> runs[2];
    for (int i = 0; i < 2; ++i) {
        runs[i].resize(cases);
        check(cudaMemset(gpu, 0, cases * sizeof(Sample)));
        comparePaths<<<cases, 1, sizeof(FixedTree)>>>(gpu, i != 0);
        check(cudaGetLastError());
        check(cudaMemcpy(runs[i].data(), gpu, cases * sizeof(Sample), cudaMemcpyDeviceToHost));
    }
    check(cudaFree(gpu));
    for (unsigned i = 0; i < cases; ++i) {
        for (unsigned j = 0; j < 6 + 7 * treeSize; ++j) {
            float a = runs[0][i].values[j], b = runs[1][i].values[j];
            if (!std::isfinite(a) || a != b) {
                std::fprintf(stderr, "Mimic trial %u, field %u differed: %g and %g\n", i, j, a, b);
                return 1;
            }
        }
    }
    std::printf("%u mimic impulse solves matched the generic traversal\n", cases);
    AverageCase* data;
    Shared* shared;
    unsigned* errors;
    check(cudaMalloc(&errors, 2 * sizeof(unsigned)));
    check(cudaMalloc(&data, cases * sizeof(AverageCase)));
    check(cudaMalloc(&shared, sizeof(Shared)));
    check(cudaMemset(errors, 0, 2 * sizeof(unsigned)));
    check(cudaFuncSetAttribute(checkAverage, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Branch)));
    checkScan<<<scans, 512>>>(errors);
    check(cudaGetLastError());
    checkAverage<<<cases, 32, sizeof(Branch)>>>(data, shared, errors);
    check(cudaGetLastError());
    unsigned failed[2]{};
    check(cudaMemcpy(failed, errors, sizeof(failed), cudaMemcpyDeviceToHost));
    check(cudaFree(errors));
    check(cudaFree(data));
    check(cudaFree(shared));
    if (failed[0] || failed[1]) {
        std::fprintf(stderr, "Incorrect batch offsets in %u checks, %u rigid velocity mismatches\n", failed[0], failed[1]);
        return 1;
    }
    std::printf("%u packed batch scans and %u rigid velocity reductions passed\n", scans, cases);
}
