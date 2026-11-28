"""Split an NVIDIA shader-cache .bin into its zstd frames, decompress each, and carve out any ELF
images (GPU binaries) found inside, so `nvdisasm` / `cuobjdump` can read them.

usage: python3 nvcache_extract.py CACHE.bin OUTDIR
"""
import os
import struct
import subprocess
import sys

data = open(sys.argv[1], "rb").read()
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
ZSTD = b"\x28\xb5\x2f\xfd"
ELF = b"\x7fELF"

offsets = []
i = data.find(ZSTD)
while i != -1:
    offsets.append(i)
    i = data.find(ZSTD, i + 1)
print(f"{len(offsets)} zstd frame candidates")

elf_count = 0
for k, start in enumerate(offsets):
    end = offsets[k + 1] if k + 1 < len(offsets) else len(data)
    r = subprocess.run(["zstd", "-d", "-c", "-q"], input=data[start:end], capture_output=True)
    raw = r.stdout
    if not raw:
        continue
    open(os.path.join(out_dir, f"frame{k:02d}.raw"), "wb").write(raw)
    elfs = []
    j = raw.find(ELF)
    while j != -1:
        elfs.append(j)
        j = raw.find(ELF, j + 1)
    print(f"frame {k}: {end - start} -> {len(raw)} bytes, ELF images at {elfs[:8]}")
    for e in elfs:
        # ELF64 header: e_shoff at 0x28 (8 bytes), e_shentsize at 0x3a, e_shnum at 0x3c (2 bytes each).
        if raw[e + 4] != 2:  # only ELFCLASS64
            continue
        shoff = struct.unpack_from("<Q", raw, e + 0x28)[0]
        shentsize, shnum = struct.unpack_from("<HH", raw, e + 0x3A)
        size = shoff + shentsize * shnum
        if size <= 0 or e + size > len(raw):
            print(f"  ELF at {e}: implausible size {size}, skipped")
            continue
        machine = struct.unpack_from("<H", raw, e + 0x12)[0]
        path = os.path.join(out_dir, f"frame{k:02d}_elf{e}.cubin")
        open(path, "wb").write(raw[e : e + size])
        elf_count += 1
        print(f"  ELF at {e}: {size} bytes, e_machine={machine} -> {os.path.basename(path)}")
print(f"{elf_count} ELF images written")
