// Portions adapted from NVIDIA PhysX. See LICENSE-PhysX.txt for terms.
#include "PxgRadixSortDesc.h"

// PhysX's three projection sorts each use 32 blocks of 4096 keys.
// Up to 4096 keys, the only nonempty segment belongs to block zero.
// Keep both dispatches and all 16 x 32 counts, including the zero bins.
extern "C" __global__ void countProjections(physx::PxgRadixSortDesc* desc, unsigned n, unsigned bit) {
    const auto& d = desc[blockIdx.x];
    __shared__ unsigned bins[16];
    unsigned i = threadIdx.x;
    if (i < 16) bins[i] = 0;
    __syncthreads();
    for (unsigned j = i; j < n; j += blockDim.x) {
        unsigned digit = (d.inputKeys[j] >> bit) & 15;
        atomicAdd(bins + digit, 1u);
    }
    __syncthreads();
    if (i < 512) d.radixBlockCounts[i] = (i & 31) ? 0 : bins[i / 32];
}

extern "C" __global__ void orderProjections(physx::PxgRadixSortDesc* desc, unsigned n, unsigned bit) {
    const auto& d = desc[blockIdx.x];
    __shared__ unsigned byWarp[16][128], base[16];
    unsigned i = threadIdx.x, lane = i & 31, warp = i >> 5;
    unsigned rows = (n + 1023) / 1024;
    for (unsigned j = i; j < 16 * 128; j += blockDim.x) byWarp[j / 128][j % 128] = 0;
    if (!warp) {
        unsigned count = lane < 16 ? d.radixBlockCounts[32 * lane] : 0;
        unsigned sum = count;
        for (unsigned k = 1; k < 16; k <<= 1) {
            unsigned value = __shfl_up_sync(0xffffffffu, sum, k);
            if (lane >= k) sum += value;
        }
        if (lane < 16) base[lane] = sum - count;
    }
    __syncthreads();
    unsigned key[4], rank[4], digit[4], earlier[4];
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        if (k >= rows) break;
        unsigned j = i + 1024 * k;
        key[k] = j < n ? d.inputKeys[j] : 0;
        rank[k] = j < n ? d.inputRanks[j] : 0;
        digit[k] = j < n ? (key[k] >> bit) & 15 : 16;
        unsigned group = __match_any_sync(0xffffffffu, digit[k]);
        earlier[k] = __popc(group & ((1u << lane) - 1));
        if (!earlier[k] && j < n) byWarp[digit[k]][warp + 32 * k] = __popc(group);
    }
    __syncthreads();
    if (warp < 16) {
        unsigned start = 0;
        for (unsigned k = 0; k < rows; ++k) {
            unsigned count = byWarp[warp][32 * k + lane], sum = count;
            for (unsigned step = 1; step < 32; step <<= 1) {
                unsigned value = __shfl_up_sync(0xffffffffu, sum, step);
                if (lane >= step) sum += value;
            }
            byWarp[warp][32 * k + lane] = start + sum - count;
            start += __shfl_sync(0xffffffffu, sum, 31);
        }
    }
    __syncthreads();
#pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        if (k >= rows) break;
        if (i + k * 1024 < n) {
            unsigned slot = base[digit[k]] + byWarp[digit[k]][32 * k + warp] + earlier[k];
            d.outputKeys[slot] = key[k];
            d.outputRanks[slot] = rank[k];
        }
    }
}
