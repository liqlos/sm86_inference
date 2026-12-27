"""GA102 test of FFMA read-port pressure, bank_timing.cu built with CUDA 13.3."""
from pathlib import Path
from sass_control import functions, slot

root = Path("build")
base = root / "bank.cubin"
fn = functions(base)["bank_timing"]
data = base.read_bytes()

for pc in (0x290, 0x4a0):
    assert slot(data, fn, pc) & 0xfff == 0x805
words = []
for i in range(32):
    word = slot(data, fn, 0x2a0 + 16*i)
    d = 32 - 4*(i//4) + i%4
    a = 36 + 8*(i//4) + i%4
    assert word == (0x7223 | d << 16 | a << 24 | (a+4) << 32 | d << 64 |
                    0x000fe200 << 96 | (int(i == 0) << 121))
    words.append(word)

# Reorder independent accumulators, retaining the first dependency wait.
# Pair swaps of A or B are undone in the input data by the driver.
for flip in range(4):
    for run in (1, 2, 4, 8, 16):
        out = bytearray(data)
        order = [start + parity + 2*j for start in range(0, 32, 2*run)
                 for parity in range(2) for j in range(run)]
        assert order[0] == 0 and sorted(order) == list(range(32))
        for i, index in enumerate(order):
            word = words[index] ^ ((flip & 1) << 24) ^ ((flip >> 1) << 32)
            offset = fn[1] + 0x2a0 + 16*i
            out[offset:offset+16] = word.to_bytes(16, "little")
        (root / f"bank-{flip}-{run}.cubin").write_bytes(out)
