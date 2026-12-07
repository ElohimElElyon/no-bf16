# no-bf16

Single-header CUDA primitives for lossless `BF16 -> float2` unpacking, branchless SWAR `BF16 -> FP16` conversion, and 128-bit in-place buffer conversion on GPUs without native `BF16`.

## Usage

```cuda
#include "no_bf16.cuh"

// Host: convert a BF16 tensor buffer to FP16 in place.
void prepare_weights(void * d_bf16, size_t n_elems, cudaStream_t stream) {
    no_bf16_convert_inplace(d_bf16, n_elems, stream);
}

// Device: unpack packed BF16x2 into lossless float2 or clamped half2.
__device__ void unpack_pair(uint32_t bf16x2, float2 & out_f32, half2 & out_f16) {
    out_f32 = no_bf16x2_to_float2(bf16x2);
    out_f16 = no_bf16x2_to_half2_safe(bf16x2);
}
```

## API

| Function | Output / Behavior |
| :--- | :--- |
| `no_bf16x2_to_float2(u)` | Lossless `bf16x2 -> float2` (`LOP3` + `SHL`) |
| `no_bf16x2_to_half2_safe(u)` | Exact `half2` in `[2^-14, 65280]`, clamps overflow to `65280`, flushes `< 2^-14` to `+-0.0` |
| `no_bf16_convert_inplace(ptr, n_elems, stream = 0)` | Host launcher converting a `BF16` device buffer to `FP16` in place (`uint4` `.CS`, 2x unroll) |

Header: [include/no_bf16.cuh](include/no_bf16.cuh)
