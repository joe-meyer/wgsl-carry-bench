# OpIAddCarry / OpUMulExtended reproducer (NVIDIA Vulkan)

Reported to NVIDIA: [forum thread](https://forums.developer.nvidia.com/t/vulkan-compute-opiaddcarry-opumulextended-compile-to-2x-the-instructions-of-equivalent-64-bit-integer-code-rtx-4070-laptop-615-71-09/390456) (2026-11-28) and [bug 7179353](https://developer.nvidia.com/bugs/7179353), under review as of 2026-12-13 (the bug page needs an NVIDIA developer sign-in).

A per-thread multi-limb multiply in GLSL (`mul.comp`), compiled two ways with glslang:

- `*_u64.spv`: each step is `uint64_t(x) * uint64_t(y) + t + c` (SPIR-V `OpUConvert` + 64-bit `OpIMul`/`OpIAdd`).
- `*_mulext.spv`: the same step from `umulExtended` + two `uaddCarry` (SPIR-V `OpUMulExtended` + `OpIAddCarry`).

Both compute the same bits. `repro.cpp` (plain Vulkan 1.2, no other dependencies) checks one repetition of
each against a CPU reference, then times it with GPU timestamps.

```sh
. /path/to/VulkanSDK/setup-env.sh   # or: export VULKAN_SDK=...; needs glslangValidator and the Vulkan headers
sh build.sh                         # builds N=8 and N=16 variants and runs them
REPRO_DEVICE=1 ./repro 8 mul_n8_u64.spv mul_n8_mulext.spv   # pick another device
```

## Observed (RTX 4070 Laptop, driver 615.71.09, Ubuntu 26.04)

`expected-output-rtx4070-615.71.09.txt`:

| | N=8 (256-bit) | N=16 (512-bit) |
|---|---|---|
| `u64` | 1529 G mac/s | 1547 G mac/s |
| `OpUMulExtended` + `OpIAddCarry` | 793 G mac/s | 765 G mac/s |

Both variants pass the check. On driver 580.178.04 the same GLSL kernels, run through a different
harness (wgpu's SPIR-V passthrough), gave the same ratio: 1419 against 757 G mac/s for N=8.

## Compiled code (`sass-615.71.09/`)

Taken from the driver's shader disk cache (`__GL_SHADER_DISK_CACHE_PATH` pointed at an empty folder).
The `.bin` holds zstd frames, and some of those hold raw SM89 code that `nvdisasm -b SM89` reads
(`nvcache_extract.py`, `disasm_frames.py`). Repeat loop for N=8, which does 64 limb products per pass:

| | loop instructions | multiplies | carry |
|---|---|---|---|
| `u64` | 250 | 64 `IMAD.WIDE.U32` | 17 `IADD3.X` |
| `OpUMulExtended` + `OpIAddCarry` | 528 | 63 `IMAD.WIDE.U32` + 64 `IMAD.HI.U32` | 0 `IADD3.X`; 112 `ISETP.GE.U32` + 78 predicated `IMAD.MOV` |

So `OpIAddCarry`'s carry-out becomes a compare and a conditional move rather than the carry flag, and
`OpUMulExtended` gets a separate `IMAD.HI.U32` next to the `IMAD.WIDE.U32` that already produces both
halves.

For reference, CUDA 13.0 on the same GPU compiles the equivalent PTX carry chain
(`mad.lo.cc` / `madc.hi.cc`) to `IADD3.X` carry-flag adds, and runs at about 1586 G mac/s for N=8.
