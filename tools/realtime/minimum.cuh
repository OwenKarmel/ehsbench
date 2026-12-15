#pragma once

// A native warp reduction on the sortable bit representation avoids a
// series of shuffles. Compare the original floats when breaking ties.
__device__ __forceinline__ float warpMinimum(float v, unsigned m) {
    int i = __float_as_int((m & (1u << (threadIdx.x & 31))) ? v : FLT_MAX);
    i = __reduce_min_sync(FULL_MASK, i ^ ((i >> 31) & 0x7fffffff));
    return __int_as_float(i ^ ((i >> 31) & 0x7fffffff));
}
