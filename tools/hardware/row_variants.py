"""SASS sweep in the real QSA pair kernel. Reinspect PCs if compiled with different ptxas."""
from pathlib import Path
import json
from sass_control import functions, slot, edit_slot, MARK

root = Path("build")
binary = root / "row.cubin"
syms = functions(binary)
name, = [n for n in syms if "sm86_rowpILi8E" in n]
(root / "row.symbol").write_text(name)
fn = syms[name]
data = binary.read_bytes()
assert slot(data, fn, 0xb660) & 4095 == 0x947
assert slot(data, fn, 0x5550) & 4095 == 0x919
for index, (name, pairs) in enumerate([
    ("unchanged", []),
    ("iterate", [(0x5550, 0x5630)]),
    ("issue_k", [(0x5550, 0x66c0)]),
    ("compute_k", [(0x66c0, 0x6900)]),
    ("issue_v", [(0x8ef0, 0x8f20)]),
    ("compute_v", [(0xa250, 0xa270)]),
    ("per_stage", [(0x5550, 0x5630), (0x66c0, 0x6900), (0xa250, 0xa270)]),
    ("priority_k", [(0x5550, 0x66c0, "start")]),
    ("priority_v", [(0x8ef0, 0xa250, "start")]),
    ("priority_pv", [(0xa250, 0xb480, "start")]),
    ("priority_qk", [(0x66c0, 0x8ef0, "start")]),
]):
    output = bytearray(data)
    edits = []
    for a, b, *flags in pairs:
        for pc, mark in [(a, flags[0] if flags else "tile"), (b, "end")]:
            word = slot(data, fn, pc)
            _, new, mask = edit_slot(word, f"{pc}:mark={mark}")
            assert (new ^ word).bit_count() == 1 and (new ^ word) & MARK
            off = fn[1] + pc
            output[off:off+16] = new.to_bytes(16, "little")
            edits.append([hex(pc), mark, f"{word:032x}", f"{new:032x}"])
    (root / f"row-{index:02d}.cubin").write_bytes(output)
    print(json.dumps(dict(mode=index+1, name=name, edits=edits)))
