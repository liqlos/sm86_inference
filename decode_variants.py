"""Experiment on the specific GA102 decode kernel identified below."""
from pathlib import Path
from hashlib import sha256
from sass_control import functions, slot, edit_slot, MARK
import json

root = Path("build")
binary = root / "qsa_decode_bench.sm_86.cubin"
data = binary.read_bytes()
syms = functions(binary)
symbol, = (n for n in syms if "sm86_qd_tilesILi3ELi5" in n)
fn = syms[symbol]
code = data[fn[1]:fn[1]+fn[2]]
if sha256(code).hexdigest() != "5738719b58411fd43e6b625ac49104badf0957907561822dac43830cdb6c333e":
    raise ValueError("Reinspect PCs and verify the exact kernel before patching")
(root / "qd.symbol").write_text(symbol)
for mode, (name, pairs) in enumerate([
    ("original", []),
    ("indices", [(0x470,0xb80)]),
    ("read_KV", [(0xb80,0x12e0)]),
    ("read_Q", [(0x12e0,0x1df0)]),
    ("score", [(0x1df0,0x3300)]),
    ("max", [(0x3300,0x3c10)]),
    ("pv", [(0x3c10,0x5700)]),
    ("pv_head", [(0x3c10,0x4000)]),
    ("whole", [(0x470,0x5700)]),
    ("read_both", [(0xa90,0x1df0)]),
    ("load_compute", [(0x470,0x1df0), (0x2300,0x3300), (0x3c10,0x5700)]),
    ("priority_KV", [(0xb80,0x12e0,"start")]),
    ("priority_Q", [(0x12e0,0x1df0,"start")]),
    ("priority_QK", [(0x1df0,0x3300,"start")]),
    ("priority_pv", [(0x3c10,0x5700,"start")]),
    ("priority_all", [(0x470,0x5700,"start")]),
    ("control", []),
], 1):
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
    (root / f"qd-{mode:02d}.cubin").write_bytes(output)
    print(json.dumps(dict(mode=mode, name=name, edits=edits)))
