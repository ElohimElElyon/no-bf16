<div align="center">

# `no-bf16`

Single-header CUDA primitives for lossless `BF16 -> FP32`, branchless SWAR `BF16 -> FP16`, and 128-bit in-place buffer conversion on pre-Ampere GPUs (`sm_60`, `sm_61`, `sm_75`).

<img src="assets/banner.png" width="420" alt="no-bf16">

</div>

## How It Works

- **Track 1 (`F32`)**: `SHL` + bitmask lifts packed `bf16x2` to lossless `float2` with zero branches.
- **Track 2 (`FP16x2`)**: `VMINU2` clamps both lanes to `65280` (`0x477F`) in one instruction, flushes magnitudes `< 2^-14` to `+-0.0` branchlessly, and converts `[2^-14, 65280]` bit-exactly to IEEE-754 `half2`.
- **In-place conversion**: `no_bf16_convert_inplace` sweeps `BF16` buffers into `FP16` at 128-bit (`uint4`, 8 elements/thread) width with automatic unaligned head/tail handling.

## Usage

```cuda
#include "no_bf16.cuh"

float2 f = no_bf16x2_to_float2(u32);     // Track 1: lossless bf16x2 -> float2
half2  h = no_bf16x2_to_half2_safe(u32); // Track 2: exact [2^-14, 65280] half2

// Host launch: 128-bit in-place BF16 -> FP16 buffer conversion
no_bf16_convert_inplace(ptr, n_elems, stream);
```

## API

| Function | Description |
| --- | --- |
| `no_bf16x2_to_float2` | Lossless `bf16x2` -> `float2` (`SHL` + mask) |
| `no_bf16x2_to_half2_safe` | Branchless `bf16x2` -> `half2` (exact on `[2^-14, 65280]`, clamps `> 65280` to `65280`, flushes `< 2^-14` to `+-0.0`) |
| `no_bf16_convert_inplace` | 128-bit `uint4` in-place `BF16 -> FP16` CUDA kernel launcher (handles unaligned head/tail) |

Header: [include/no_bf16.cuh](include/no_bf16.cuh) | License: [MIT](LICENSE)
