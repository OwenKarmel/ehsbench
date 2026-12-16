// Compare each stable digit pass with the pinned PhysX implementation,
// including repeated keys, the final rank payload and the entire histogram.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include "midphase.inl"
#include "RadixSort.cuh"
#include "../tools/realtime/projections.cuh"

using physx::PxgRadixSortDesc;

namespace {
struct Results {
    unsigned keys[4096], ranks[4096], counts[512];
};

__global__ void stockCount(PxgRadixSortDesc* a, unsigned n, unsigned bit) {
    const auto& d = a[blockIdx.y];
    radixSortSingleBlock<32>((uint4*)d.inputKeys, (uint4*)d.inputRanks, n, bit, d.radixBlockCounts);
}

__global__ void stockOrder(PxgRadixSortDesc* a, unsigned n, unsigned bit) {
    const auto& d = a[blockIdx.y];
    radixSortCalculateRanks<32>((uint4*)d.inputKeys, (uint4*)d.inputRanks, n, bit, d.radixBlockCounts,
                                d.outputKeys, d.outputRanks);
}

void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(err));
        std::exit(2);
    }
}
} // namespace

int main() {
    Results input[3]{}, output[6], *device;
    PxgRadixSortDesc desc[6]{}, *gpu;
    check(cudaMalloc(&device, 9 * sizeof(Results)));
    check(cudaMalloc(&gpu, sizeof(desc)));
    for (unsigned i = 0; i < 6; ++i) {
        auto& d = desc[i];
        d.inputKeys = device[i % 3].keys;
        d.inputRanks = device[i % 3].ranks;
        d.outputKeys = device[3 + i].keys;
        d.outputRanks = device[3 + i].ranks;
        d.radixBlockCounts = device[3 + i].counts;
    }
    check(cudaMemcpy(gpu, desc, sizeof(desc), cudaMemcpyHostToDevice));
    std::mt19937 rng(0);
    for (unsigned n = 4; n <= 4096; n += 4) {
        for (unsigned i = 0; i < n; ++i) {
            input[0].keys[i] = rng();
            input[1].keys[i] = (i % 3) * 0x55555555u;
            input[2].keys[i] = 0xffffffffu;
            for (auto& a : input) a.ranks[i] = rng();
        }
        check(cudaMemcpy(device, input, sizeof(input), cudaMemcpyHostToDevice));
        for (unsigned bit = 0; bit < 32; bit += 4) {
            check(cudaMemset(device + 3, 0xcd, sizeof(output)));
            stockCount<<<dim3(32, 3), 1024>>>(gpu, n, bit);
            stockOrder<<<dim3(32, 3), 1024>>>(gpu, n, bit);
            countProjections<<<3, n <= 512 ? 512 : 1024>>>(gpu + 3, n, bit);
            orderProjections<<<3, n <= 512 ? 512 : 1024>>>(gpu + 3, n, bit);
            check(cudaGetLastError());
            check(cudaMemcpy(output, device + 3, sizeof(output), cudaMemcpyDeviceToHost));
            if (std::memcmp(output, output + 3, sizeof(output) / 2)) {
                std::fprintf(stderr, "Projection sort mismatch for %u keys at bit %u\n", n, bit);
                return 1;
            }
        }
    }
    check(cudaFree(gpu));
    check(cudaFree(device));
    std::puts("24576 projection passes matched PhysX, including ties and all block counts");
}
