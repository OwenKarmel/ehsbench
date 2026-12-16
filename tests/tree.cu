// Differential check of the shared prefix used by the mimic solver.
// Run both traversals on fresh copies of the same tree and impulses.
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
}
