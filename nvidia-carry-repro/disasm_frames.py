"""Disassemble every decompressed cache frame that contains SM89 code, and summarise each kernel.

For each FRAMEDIR/frame*.raw holding the 16-byte EXIT encoding, the code is assumed to start at the
EXIT's offset modulo 16. Writes frameNN.sass and frameNN.txt ("ADDR OPCODE ..." lines) and prints,
per kernel: instruction count, wide and high multiplies, carry-flag adds, compares, and the loop
bounds taken from the backward branch.

usage: python3 disasm_frames.py FRAMEDIR NVDISASM
"""
import glob
import os
import re
import subprocess
import sys

frame_dir, nvdisasm = sys.argv[1:3]
EXIT = bytes.fromhex("4d090000000000000000800300ea0f00")
for raw in sorted(glob.glob(os.path.join(frame_dir, "frame*.raw"))):
    d = open(raw, "rb").read()
    i = d.find(EXIT)
    if i < 0:
        continue
    code = raw[:-4] + ".code"
    open(code, "wb").write(d[i % 16 :])
    r = subprocess.run([nvdisasm, "-b", "SM89", code], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"{os.path.basename(raw)}: nvdisasm failed: {r.stderr.strip()[:100]}")
        continue
    sass = raw[:-4] + ".sass"
    open(sass, "w").write(r.stdout)
    rows = []
    for line in r.stdout.splitlines():
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", line)
        if m:
            rows.append((int(m.group(1), 16), m.group(2)))
    open(raw[:-4] + ".txt", "w").write("\n".join(f"{a:04x} {t}" for a, t in rows) + "\n")
    back = [(a, int(m.group(1), 16)) for a, t in rows for m in [re.search(r"BRA 0x([0-9a-f]+)", t)] if m and int(m.group(1), 16) < a]
    lo, hi = (back[0][1], back[0][0]) if back else (0, rows[-1][0] if rows else 0)
    loop = [t for a, t in rows if lo <= a <= hi]

    def op(t):
        p = t.split()
        return p[1] if p and p[0].startswith("@") and len(p) > 1 else (p[0] if p else "")

    ops = [op(t) for t in loop]
    count = lambda name: sum(1 for o in ops if o == name)
    print(
        f"{os.path.basename(raw)}: {len(rows)} instr; loop 0x{lo:x}..0x{hi:x}: {len(loop)} instr, "
        f"IMAD.WIDE.U32 {count('IMAD.WIDE.U32')}, IMAD.HI.U32 {count('IMAD.HI.U32')}, "
        f"IADD3.X {count('IADD3.X')}, ISETP.GE.U32.AND {count('ISETP.GE.U32.AND')}, "
        f"predicated IMAD.MOV {sum(1 for t in loop if t.startswith('@') and ' IMAD.MOV ' in ' ' + t + ' ')}"
    )
