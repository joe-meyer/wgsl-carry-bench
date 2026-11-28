#!/bin/sh
# Builds the two SPIR-V variants for N=8 and N=16 and the runner, then runs them.
# Needs glslangValidator and the Vulkan headers/loader (any recent Vulkan SDK), and a C++17 compiler.
set -e
: "${VULKAN_SDK:?set VULKAN_SDK (or source the SDK's setup-env.sh)}"
for n in 8 16; do
    glslangValidator -V --target-env vulkan1.1 -DN=$n -o mul_n${n}_u64.spv mul.comp
    glslangValidator -V --target-env vulkan1.1 -DN=$n -DMULEXT -o mul_n${n}_mulext.spv mul.comp
done
c++ -O2 -std=c++17 repro.cpp -o repro -I"$VULKAN_SDK/include" -L"$VULKAN_SDK/lib" -l:libvulkan.so.1
./repro 8 mul_n8_u64.spv mul_n8_mulext.spv
./repro 16 mul_n16_u64.spv mul_n16_mulext.spv
