"""Vary the three sm_86 attention loops in build/pp_bench.sm_86.cubin after inspecting q59.sass."""
from pathlib import Path
import json
import re

from sass_control import ARITHMETIC, YIELD, edit_slot, functions, slot

root = Path("build")
binary = root / "pp_bench.sm_86.cubin"
code = binary.read_bytes()
symbols = functions(binary)
name, = [s for s in symbols if "sm86_rowp_retainILi2ELi28431E" in s]
func = symbols[name]
(root / "retain.symbol").write_text(name)
asm = (root / "q59.sass").read_text()
assert f"Function : {name}" in asm
# loop start, next K request, wait for V, next V request, back edge
loops = [(0x72c0, 0x9730, 0xb240, 0xbbf0, 0xd0e0),
         (0xdab0, 0xf790, 0x10810, 0x10e90, 0x12110),
         (0x12ad0, 0x147c0, 0x15840, 0x15eb0, 0x17130)]
for start, k, v, nxt, end in loops:
    for pc, op in [(k, "LDGSTS"), (v, "DEPBAR"), (nxt, "LDGSTS"), (end, "BRA " + hex(start))]:
        assert re.search(r"/\*" + f"{pc:04x}" + r"\*/\s+" + op, asm), hex(pc)
    assert slot(code, func, end) & 4095 == 0x947


def marks(i, j, kind):
    for loop in loops:
        for target, mark in [(loop[i], kind), (loop[j], "end")]:
            for pc in range(target, loop[-1]+16, 16):
                word = slot(code, func, pc)
                try:
                    edit_slot(word, f"{pc}:mark={mark}")
                except ValueError:
                    continue
                yield pc, f"mark={mark}"
                break
            else:
                raise ValueError(hex(target))


def yields(every, enable=True):
    for start, *_, end in loops:
        n = 0
        for pc in range(start, end, 16):
            word = slot(code, func, pc)
            if word & 4095 not in ARITHMETIC or word & (15 << 122) or bool(word & YIELD) != enable:
                continue
            if enable and (word >> 105) & 15 > 2:
                continue
            n += 1
            if n % every == 0:
                yield pc, "yield=on" if enable else "yield=off"


variants = [("unchanged", []), ("original_yield_off", yields(1, False))]
variants += [(f"yield_{step}", yields(step)) for step in (1, 2, 4, 8, 16, 32)]
for kind in ("tile", "start"):
    for label, i, j in [("qk", 0, 1), ("softmax", 1, 2), ("pv", 3, 4), ("loop", 0, 4)]:
        variants.append((label + "_" + kind, marks(i, j, kind)))
for i, (label, changes) in enumerate(variants):
    data = bytearray(code)
    pcs = []
    for pc, setting in changes:
        word = slot(code, func, pc)
        _, new, mask = edit_slot(word, f"{pc}:{setting}")
        assert (new ^ word).bit_count() == 1 and (new ^ word) & mask
        idx = func[1] + pc
        data[idx:idx+16] = new.to_bytes(16, "little")
        pcs.append(hex(pc))
    (root / f"retain-{i:02d}.cubin").write_bytes(data)
    print(json.dumps(dict(mode=i+1, name=label, changes=len(pcs), pcs=pcs if len(pcs) <= 6 else [])))
