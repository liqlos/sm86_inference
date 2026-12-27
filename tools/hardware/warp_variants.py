"""sm_86 issue-priority probes. PCs refer to warp_timing compiled with CUDA 13.3."""
from pathlib import Path
import json
from sass_control import functions, slot, edit_slot, MARK, YIELD

root = Path("build")
base = root / "warp.cubin"
fn = functions(base)["warp_timing"]
data = base.read_bytes()
ops = {pc: slot(data, fn, pc) for pc in range(0, fn[2], 16)}
assert all(ops[i] & 0xfff == 0x824 for i in (0x150, 0x160, 0x1e0, 0x1f0, 0x2c0, 0x2e0))
assert ops[0x6e0] & 0xfff == 0x947 and ops[0x2d0] & 0xfff == 0x810
assert sum((ops[pc] & 0xfff) == 0x824 for pc in range(0x2c0, 0x6e0, 16)) == 64
variants = (
    ("native", False, {}),
    ("yield", True, {}),
    ("warp0_high", True, {0x1e0: "start"}),
    ("warp0_low", True, {0x1e0: "tile", 0x1f0: "end"}),
    ("others_high", True, {0x150: "start"}),
    ("warp0_reset", True, {0x1e0: "start", 0x1f0: "end"}),
    ("loop_align", True, {0x2c0: "tile", 0x2d0: "end"}),
)
for i, (name, switch, marks) in enumerate(variants):
    output = bytearray(data)
    bits = 0
    for pc, word in ops.items():
        args = []
        if switch and (pc in (0x160, 0x1f0) or 0x2c0 <= pc < 0x6e0) and word & YIELD:
            args.append("yield=on")
        if pc in marks:
            args.append("mark=" + marks[pc])
        if args:
            _, new, mask = edit_slot(word, f"{pc}:" + ",".join(args))
            assert not ((new ^ word) & ~(mask & (MARK | YIELD)))
            off = fn[1] + pc
            output[off:off+16] = new.to_bytes(16, "little")
            bits += (new ^ word).bit_count()
    (root / f"warp-{i}.cubin").write_bytes(output)
    print(json.dumps(dict(index=i, name=name, switch=switch, marks={hex(k): v for k, v in marks.items()}, changed_bits=bits)))
