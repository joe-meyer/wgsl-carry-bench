# wgsl-carry-bench

Big-integer multiplication with and without native add-with-carry and extended multiply.

WGSL has no add-with-carry, no extended multiply (the high word of a 32x32 product) and no 64-bit
integers (checked against gpuweb/gpuweb trunk, 2026-11-26; see
[gpuweb#1565](https://github.com/gpuweb/gpuweb/issues/1565) and
[gpuweb#273](https://github.com/gpuweb/gpuweb/issues/273)). A shader that does multi-limb arithmetic
on the web therefore rebuilds every carry and every high word from `u32` operations. SPIR-V has both
`OpIAddCarry` and `OpUMulExtended`; MSL has `mulhi`; GLSL has `uaddCarry` and `umulExtended`.

This runs the same unrolled per-thread kernels three ways on the selected GPU and reports the time
of each relative to the native-instruction version:

| kernel | what it is | runs in a browser |
|---|---|---|
| `wgsl u32` | the primitives rebuilt from `u32` operations: the high word from four 16x16 products, each carry found by comparing a sum with an operand | yes: this is what WebGPU allows today |
| `wgsl u64` | `u64` arithmetic; wgpu's native-only `SHADER_INT64` | no |
| `spirv carry+mulext` | the same kernel written directly in SPIR-V with `OpIAddCarry` and `OpUMulExtended`, loaded through wgpu's SPIR-V passthrough (Vulkan only) | no: WGSL cannot express it |

The operations are an `n`-limb multiplication (full `2n`-limb product) and an `n`-limb Montgomery
multiplication (CIOS, result in `[0, 2n)`), one number per thread, at 256, 512 and 1,024 bits. Every
kernel's output is compared with exact big-integer arithmetic (edge cases first, then random operands)
before it is timed; a kernel that fails prints no rate and the exit status is nonzero. The unit of
work is one `mac(x, y, t, c) = x * y + t + c` step (as a low and a high word) and `G mac/s` counts
those: `n^2` per product, `2 n^2` per Montgomery multiplication.

```
cargo run --release                                        # every adapter-supported kernel, all sizes
BENCH_ADAPTER=4070 BENCH_BACKEND=vulkan cargo run --release -- --limbs 8,16 --ops mul
cargo run --release -- --limbs 2 --ops mul --dump-spirv mul2.txt   # disassembly of the SPIR-V kernel (+ .spv)
```

Timing is a slope: a dispatch of 2 repetitions per thread is timed (best of 3), the repetitions are
doubled until one dispatch takes about `--budget` (0.25) seconds, and the rate is
`threads x (R_long - 2) / (t_long - t_short)`, with 65,536 threads of workgroup size 64. Each repetition
feeds its result back into the left operand, so nothing can be hoisted.

## Results

G mac/s (higher is faster). "u32 / native" is how many times longer the WGSL-expressible version takes
than the SPIR-V carry+mulext version; "u64 / native" is the same for the `u64` version (below 1 means
`u64` is faster than the native carry and extended-multiply instructions).

| | multiply 256 | 512 | 1024 | Montgomery 256 | 512 | 1024 |
|---|---|---|---|---|---|---|
| **RTX 4070 Laptop** (NVIDIA 580.178.04, Linux, Vulkan) | | | | | | |
| wgsl u32 | 487 | 468 | 203 | 428 | 286 | 204 |
| spirv carry+mulext | 772 | 754 | 646 | 765 | 737 | 625 |
| wgsl u64 | 1391 | 1528 | 1536 | 1504 | 1490 | 1518 |
| u32 / native | 1.59x | 1.61x | 3.18x | 1.79x | 2.58x | 3.07x |
| u64 / native | 0.56x | 0.49x | 0.42x | 0.51x | 0.49x | 0.41x |
| **RX 6700 XT** (AMD proprietary, Windows 11, Vulkan) | | | | | | |
| wgsl u32 | 230 | 220 | 212 | 226 | 215 | 211 |
| spirv carry+mulext | 480 | 465 | 448 | 460 | 459 | 439 |
| wgsl u64 | 545 | 532 | 482 | 525 | 526 | 480 |
| u32 / native | 2.09x | 2.12x | 2.11x | 2.03x | 2.14x | 2.08x |
| u64 / native | 0.88x | 0.87x | 0.93x | 0.88x | 0.87x | 0.91x |
| **Radeon 780M** (RADV, Mesa 26.0.8, Linux, Vulkan) | | | | | | |
| wgsl u32 | 90 | 91 | 87 | 88 | 88 | 78 |
| spirv carry+mulext | 141 | 142 | 140 | 136 | 138 | 140 |
| wgsl u64 | 166 | 165 | 165 | 164 | 166 | 168 |
| u32 / native | 1.57x | 1.57x | 1.61x | 1.54x | 1.57x | 1.79x |
| u64 / native | 0.85x | 0.86x | 0.85x | 0.83x | 0.83x | 0.83x |

The RTX 4070 was run twice; the second run agrees with the first to within 3% (ratios 1.60, 1.62, 3.24,
1.79, 2.56, 3.29 for `u32 / native`). The other two devices are single runs. The WGSL `u32` and `u64`
rows match the figures from an earlier, WGSL-only version of this benchmark to within about 2%.

## What this shows

- On all three GPUs the version a browser can run (`wgsl u32`) is slower than the same algorithm with
  native carry and extended-multiply instructions: 1.5x to 2.1x on the AMD parts, and 1.6x to 3.2x on
  the RTX 4070 (3.1x to 3.2x at 1,024 bits).
- A 64-bit integer type is faster still. `wgsl u64` beats the carry+mulext form on every device,
  by 1.1x to 1.2x on the AMD parts and by 1.8x to 2.4x on the RTX 4070. Our reading, not verified with a
  disassembler: the drivers turn `u64(x) * u64(y) + ...` into one wide multiply-add instruction, while
  `OpUMulExtended` followed by two `OpIAddCarry` and two adds is several. If so, the primitive that maps
  best onto this hardware is a fused wide multiply-add (`x * y + t + c` to a low and a high word), not
  separate carry and multiply-high operations. SPIR-V has no such instruction, so it can only be
  expressed through `u64` or by hoping the driver pattern-matches the sequence; we did not test other
  instruction sequences.

## What it does not show

- **Vulkan only for the native arm.** Metal (`mulhi`), DX12 and WebGPU's own backends (Dawn, Firefox,
  Safari) are not measured; Metal in particular lacks 64-bit integer math on some hardware
  ([gpuweb#5152](https://github.com/gpuweb/gpuweb/issues/5152)), and HLSL has no high multiply.
- **Not a browser measurement of the native arm** (it cannot exist there). The `wgsl u32` kernels were
  also run in Chromium 156 (Windows 11, RX 6700 XT) from the same generated WGSL in an earlier version of
  this benchmark and ran within about 4% of the native-Vulkan `wgsl u32` figures above (one run, not
  part of this crate).
- **One emulation.** The `u32` rebuild here is the straightforward one. A cleverer one could narrow the
  gap; none was tried. The `spirv` kernel likewise is one instruction sequence.
- One thread per number, no subgroups, three sizes, one or two runs per device, no profiler counters or
  disassembly of what each driver emits. At 1,024 bits the RTX 4070's `wgsl u32` rate drops (468 to 203
  G mac/s between 512 and 1,024 bits for the product) while the other two kernels hold steady; the
  cause was not investigated.
- Intel and Apple GPUs were not tested.

## NVIDIA: `OpIAddCarry` / `OpUMulExtended` reproducer

[`nvidia-carry-repro/`](nvidia-carry-repro/) is a standalone plain-Vulkan reproducer for the slow
`spirv carry+mulext` rows above. On an RTX 4070 Laptop (drivers 580.178.04 and 615.71.09), a multiply
built from `OpUMulExtended` + `OpIAddCarry` runs at about half the speed of the same multiply written
with 64-bit integers. The driver's compiled code shows the carries done with compares and conditional
moves instead of the carry flag, and an extra high multiply per step. The folder has the GLSL kernel, a
C++ runner, the machine code, and the scripts used to read it from the driver's shader cache.

**Reported to NVIDIA:** [forum thread](https://forums.developer.nvidia.com/t/vulkan-compute-opiaddcarry-opumulextended-compile-to-2x-the-instructions-of-equivalent-64-bit-integer-code-rtx-4070-laptop-615-71-09/390456) (2026-11-28) and [bug 7179353](https://developer.nvidia.com/bugs/7179353), which NVIDIA is reviewing as of 2026-12-13. The bug page needs an NVIDIA developer sign-in.

## Layout

- `src/main.rs`: device and adapter selection, inputs, exact check, timing, table.
- `src/wgsl.rs`: the WGSL generators (`u32` and `u64` forms).
- `src/spirv.rs`: the SPIR-V generator (built with `rspirv`). It builds the same unrolled structure as
  the WGSL kernels; the only difference is how `mac` and `adc` are formed.

`Cargo.lock` is copied from a project that builds against wgpu trunk commit `60cef2b`, which is what
`Cargo.toml` pins: a fresh resolve picks a `lock_api` that this wgpu revision does not compile against.

## License

[CC0 1.0](LICENSE): public domain, to the extent the law allows. Use any of it for anything, without asking or crediting.
