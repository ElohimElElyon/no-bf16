// MIT
// Copyright (c) 2026 ElohimElElyon
//
// BF16 emulation & FP16 conversion primitives for pre-Ampere CUDA architectures
// without native BF16 hardware (NV130 sm_60, NV134 sm_61, NV168 sm_75).
//
//   no_bf16x2_to_float2     : lossless bf16x2 -> float2 (LOP3 + SHL)
//   no_bf16x2_to_half2_safe    : exact IEEE-754 half2 for [2^-14, 65280],
//                                clamps >65280 to 65280, flushes <2^-14 to +-0.0
//                                (7-instr F2FP on sm_75+; 10-instr pure-INT PRMT+LOP3 on sm_60/sm_61)
//   no_bf16x2_to_half2_noclamp : 7-ALU pure-INT PRMT+LOP3 fast path for finite |x| <= 65280
//                                (skips overflow clamp; -30% ALU on sm_60 weight loaders)
//   no_bf16_convert_inplace    : in-place BF16 -> FP16 buffer conversion (128-bit .CS unroll x2)

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>

// ----------------------------------------------------------------------------
// Track 1: Lossless F32
// ----------------------------------------------------------------------------

__device__ __forceinline__ float2 no_bf16x2_to_float2(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}

// ----------------------------------------------------------------------------
// Track 2: Dual-FP16 (lo -> lo, hi -> hi in-place)
// ----------------------------------------------------------------------------

__device__ __forceinline__ half2 no_bf16x2_to_half2_safe(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float f0 = __uint_as_float(u << 16);
    float f1 = __uint_as_float(u & 0xFFFF0000u);
    f0 = fminf(fmaxf(f0, -65280.0f), 65280.0f);
    f1 = fminf(fmaxf(f1, -65280.0f), 65280.0f);
    return __float22half2_rn(make_float2(f0, f1));
#else
    const uint32_t u_hi = u | 0x80008000u;
    const uint32_t c    = u_hi - 0x47804780u;
    const uint32_t t    = u_hi - 0x38803880u;
    const uint32_t diff = u_hi - 0x38003800u;
    uint32_t cmask, tmask, d1, d3, res;
    asm("prmt.b32 %0, %1, 0, 0xBB99;" : "=r"(cmask) : "r"(c));
    asm("prmt.b32 %0, %1, 0, 0xBB99;" : "=r"(tmask) : "r"(t));
    // Clear bit 15 before << 3 so low-lane bit 15 cannot leak into high lane.
    asm("lop3.b32 %0, %1, %2, 0x0FFF0FFF, 0x80;" : "=r"(d1) : "r"(diff), "r"(tmask));
    asm("lop3.b32 %0, %1, 0x7BF87BF8, %2, 0xD8;" : "=r"(d3) : "r"(d1 << 3), "r"(cmask));
    asm("lop3.b32 %0, %1, %2, 0x80008000, 0xF8;" : "=r"(res) : "r"(d3), "r"(u));
    return *reinterpret_cast<const half2 *>(&res);
#endif
}

// 7-ALU pure-INT PRMT+LOP3 fast path for finite |x| <= 65280 (e.g. BF16 model weights):
// Flushes <2^-14 to +-0.0; skips >65280 saturation clamp (-30% ALU on sm_60/sm_61).
__device__ __forceinline__ half2 no_bf16x2_to_half2_noclamp(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    return __float22half2_rn(no_bf16x2_to_float2(u));
#else
    const uint32_t u_hi = u | 0x80008000u;
    const uint32_t t    = u_hi - 0x38803880u;
    const uint32_t diff = u_hi - 0x38003800u;
    uint32_t tmask, d1, res;
    asm("prmt.b32 %0, %1, 0, 0xBB99;" : "=r"(tmask) : "r"(t));
    asm("lop3.b32 %0, %1, %2, 0x0FFF0FFF, 0x80;" : "=r"(d1) : "r"(diff), "r"(tmask));
    asm("lop3.b32 %0, %1, %2, 0x80008000, 0xF8;" : "=r"(res) : "r"(d1 << 3), "r"(u));
    return *reinterpret_cast<const half2 *>(&res);
#endif
}

// ----------------------------------------------------------------------------
// In-place BF16 -> FP16 buffer conversion (128-bit uint4, streaming .CS, unroll x2)
// ----------------------------------------------------------------------------

namespace no_bf16_detail {

__device__ __forceinline__ uint16_t bf16_to_fp16_safe_u16(uint16_t x) {
    const uint32_t mag = x & 0x7FFFu;
    const uint32_t mc  = mag < 0x477Fu ? mag : 0x477Fu;
    const uint32_t r   = mc >= 0x3880u ? ((mc - 0x3800u) << 3) : 0u;
    return static_cast<uint16_t>((x & 0x8000u) | r);
}

__device__ __forceinline__ uint4 cvt_bf16x8_u4(uint4 v) {
    const half2 h0 = no_bf16x2_to_half2_safe(v.x);
    const half2 h1 = no_bf16x2_to_half2_safe(v.y);
    const half2 h2 = no_bf16x2_to_half2_safe(v.z);
    const half2 h3 = no_bf16x2_to_half2_safe(v.w);
    return make_uint4(
        *reinterpret_cast<const uint32_t *>(&h0),
        *reinterpret_cast<const uint32_t *>(&h1),
        *reinterpret_cast<const uint32_t *>(&h2),
        *reinterpret_cast<const uint32_t *>(&h3));
}

template <int = 0>
__global__ void no_bf16_inplace_kernel(uint16_t * ptr, uint32_t head, uint32_t n_vec8, uint32_t tail) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (tid < head) {
        ptr[tid] = bf16_to_fp16_safe_u16(ptr[tid]);
    }

    uint4 * vptr = reinterpret_cast<uint4 *>(ptr + head);
    const uint32_t stride2 = stride << 1;
    uint32_t i = tid;
    for (; i + stride < n_vec8; i += stride2) {
        const uint4 v0 = __ldcs(vptr + i);
        const uint4 v1 = __ldcs(vptr + i + stride);
        __stcs(vptr + i,          cvt_bf16x8_u4(v0));
        __stcs(vptr + i + stride, cvt_bf16x8_u4(v1));
    }
    if (i < n_vec8) {
        __stcs(vptr + i, cvt_bf16x8_u4(__ldcs(vptr + i)));
    }

    uint16_t * tptr = ptr + head + (static_cast<size_t>(n_vec8) << 3);
    if (tid < tail) {
        tptr[tid] = bf16_to_fp16_safe_u16(tptr[tid]);
    }
}

} // namespace no_bf16_detail

#if defined(__CUDACC__)
inline void no_bf16_convert_inplace(void * ptr, size_t n_elems, cudaStream_t stream = 0) {
    if (n_elems == 0 || ptr == nullptr) {
        return;
    }
    uint16_t * p16 = static_cast<uint16_t *>(ptr);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p16);
    const size_t rem_bytes = (16u - (addr & 15u)) & 15u;
    const uint32_t head = static_cast<uint32_t>(n_elems < (rem_bytes >> 1) ? n_elems : (rem_bytes >> 1));
    const size_t body_elems = n_elems - head;
    const uint32_t n_vec8 = static_cast<uint32_t>(body_elems >> 3);
    const uint32_t tail   = static_cast<uint32_t>(body_elems & 7u);

    constexpr unsigned int kBlock = 256;
    const size_t needed = n_vec8 > 0 ? ((static_cast<size_t>(n_vec8) + kBlock - 1) / kBlock) : 1;
    const unsigned int grid = static_cast<unsigned int>(needed < 4096 ? needed : 4096);
    no_bf16_detail::no_bf16_inplace_kernel<><<<grid, kBlock, 0, stream>>>(p16, head, n_vec8, tail);
}
#endif
