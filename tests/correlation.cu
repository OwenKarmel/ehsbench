// Differential test for the convex/mesh contact manifolds. Both kernels see
// the same synthetic inputs, including the same order and exact depth ties.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "../tools/realtime/midphase.cu"

namespace {
constexpr unsigned pairsPerBatch = 16;
constexpr unsigned stride = 16384;
constexpr unsigned capacity = stride * pairsPerBatch;
using Manifold = PxgPersistentContactMultiManifold;

struct Batch {
    ConvexMeshPair pairs[pairsPerBatch];
    Manifold expected[pairsPerBatch], actual[pairsPerBatch];
    ConvexTriContacts groups[capacity];
    ConvexTriContact points[capacity * 7];
    ConvexTriNormalAndIndex triangles[capacity];
    PxReal depths[capacity];
    unsigned scratch[capacity];
    PxReal* d;
    ConvexTriNormalAndIndex* t;
    const ConvexTriContacts* g;
};

__device__ unsigned next(unsigned& x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

__global__ void generate(Batch* b, unsigned seed) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned k = i / stride, j = i % stride;
    unsigned rng = (i + 1) * 123456791u + (seed + 5) * 24517843u;
    unsigned mode = (seed + k) % 8;
    if (!i) {
        b->d = b->depths;
        b->t = b->triangles;
        b->g = b->groups;
    }
    if (!j) {
        // Empty, small, partial groups, both sides of a compaction boundary,
        // exact capacity and overflow into the SDK fallback.
        constexpr int sizes[] = {0, 31, 127, 128, 129, 255, 512, 513, 1023, 2031, 4096, 5775,
                                 8191, 8192, 8193, 16384};
        auto& pair = b->pairs[k];
        pair.aToB = PxTransform(PxVec3(.21f, -.17f, .07f), PxQuat(.6f, 0.f, 0.f, .8f));
        pair.count = sizes[k];
        pair.startIndex = i;
        pair.cmIndex = k;
    }
    // Include sparse patches, coincident points, flat and curved surfaces.
    auto coord = [&]() { return (int(next(rng) % 41) - 20) * .01f; };
    unsigned count = mode == 0 ? 0 : 1 + next(rng) % 7;
    if (mode == 1 && next(rng) % 16) count = 0;
    PxVec3 normal(0.f, 0.f, 1.f);
    if (mode >= 4) normal = PxVec3(coord(), coord(), mode == 4 ? 1.f : coord()).getNormalized();
    if (normal.isZero()) normal.y = 1.f;
    b->triangles[i].normal = normal;
    b->triangles[i].index = j | (count << ConvexTriNormalAndIndex::NbContactsShift);
    b->groups[i].index = i * 7;
    float depth = FLT_MAX;
    for (unsigned n = 0; n < count; ++n) {
        float s = mode == 2 ? -.002f : coord() * .01f;
        depth = fminf(depth, s);
        float4 v = mode == 3 ? make_float4(0.f, .1f, 0.f, s) : make_float4(coord(), coord(), coord(), s);
        b->points[i * 7 + n].contact_sepW = v;
    }
    b->depths[i] = mode == 7 && next(rng) % 2 ? FLT_MAX : depth;
}

__global__ void reference(Batch* b, float bias) {
    __shared__ __align__(16) char scratch[sizeof(Scratch)];
    correlate(b->pairs, &b->t, &b->g, &b->d, b->scratch, reinterpret_cast<Scratch*>(scratch),
              b->expected, nullptr, pairsPerBatch, bias, b->points, nullptr);
}

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(status));
    std::exit(1);
}

bool equal(const Manifold& a, const Manifold& b) {
    if (a.mNbManifolds != b.mNbManifolds) return false;
    if (!a.mNbManifolds) return true;
    // The fourth element of the translation is padding.
    if (std::memcmp(&a.mRelativeTransform.q, &b.mRelativeTransform.q, 4 * sizeof(float)) ||
        std::memcmp(&a.mRelativeTransform.p, &b.mRelativeTransform.p, 3 * sizeof(float))) return false;
    for (unsigned j = 0; j < a.mNbManifolds; ++j) {
        if (a.mNbContacts[j] != b.mNbContacts[j]) return false;
        for (unsigned k = 0; k < a.mNbContacts[j]; ++k)
            if (std::memcmp(&a.mContacts[j][k], &b.mContacts[j][k], offsetof(PxgContact, pad))) return false;
    }
    return true;
}
} // namespace

int main() {
    Batch* b;
    check(cudaMalloc(&b, sizeof(Batch)));
    constexpr unsigned trials = 64;
    for (unsigned i = 0; i < trials; ++i) {
        float bias = (i / 8) * .0001f;
        generate<<<capacity / 256, 256>>>(b, i);
        check(cudaGetLastError());
        correlatePairs<<<pairsPerBatch, dim3(32, 16)>>>(b->pairs, &b->d, &b->t, &b->g, b->actual, nullptr,
                                                         b->scratch, pairsPerBatch, bias, b->points, nullptr);
        check(cudaGetLastError());
        // The SDK compacts the originals in place. Regenerate before its turn.
        generate<<<capacity / 256, 256>>>(b, i);
        reference<<<pairsPerBatch, 32>>>(b, bias);
        check(cudaGetLastError());
        Manifold expected[pairsPerBatch], actual[pairsPerBatch];
        check(cudaMemcpy(expected, b->expected, sizeof(expected), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(actual, b->actual, sizeof(actual), cudaMemcpyDeviceToHost));
        for (unsigned k = 0; k < pairsPerBatch; ++k) {
            if (equal(expected[k], actual[k])) continue;
            std::fprintf(stderr, "Manifold mismatch at seed %u, pair %u\n", i, k);
            return 1;
        }
    }
    check(cudaFree(b));
    std::printf("%u convex/mesh pairs matched the SDK\n", trials * pairsPerBatch);
}
