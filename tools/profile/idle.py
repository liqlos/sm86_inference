import csv
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def file_id(name):
    value = 2166136261
    for c in name.encode():
        value = ((value ^ c) * 16777619) & 0xffffffff
    return value & 4095


def sites():
    root = Path(__file__).resolve().parents[2]
    src = root / "build/idle/engine/src"
    files = list(src.rglob("*.cu")) + list(src.rglob("*.cuh")) + list((root / "kernels").rglob("*.cu")) + list((root / "kernels").rglob("*.cuh"))
    names = {}
    for f in files:
        lines = f.read_text().splitlines()
        for i, line in enumerate(lines):
            if "QE_IDLE_PROBE_SITE;" in line:
                head = " ".join(lines[max(0, i - 18):i + 1]).split("__global__")[-1]
                match = re.search(r'void\s+(?:__launch_bounds__\s*\(.+?\)\s+)?(\w+)\s*\(', head)
                names[file_id(f.name) << 20 | (i + 1)] = match[1] if match else f"{f.name}:{i+1}"
    return names


def measure(grid, sms, threads):
    grid.sort()
    kept = [t for t in grid if t[1] > t[0]]
    if not kept:
        return None
    start, end = kept[0][0], max(t[1] for t in kept)
    spans = end - start
    busy = 0
    last = {}
    for a, b, sm, blk in kept:
        busy += max(0, b - max(a, last.get(sm, 0)))
        last[sm] = max(b, last.get(sm, 0))
    return [spans / 1000, len(last), 100 * busy / (spans * sms), median(b - a for a, b, _, _ in kept) / 1000,
            (kept[-1][0] - start) / 1000, (end - kept[-1][0]) / 1000, 100 * sum(b - a for a, b, _, _ in kept)
            * threads / (sms * 1536 * spans)]


def summarize(file):
    data = Path(file).read_bytes()
    magic, count, sms, issued = struct.unpack_from("<4I", data)
    if magic != 0x31454449 or count != issued or len(data) != 16 + 32 * count:
        raise ValueError((magic, count, sms, issued, len(data)))
    names = sites()
    cells = defaultdict(list)
    stats = defaultdict(list)
    for a, b, meta, smid, idx, blocks in struct.iter_unpack("<QQ4I", memoryview(data)[16:]):
        threads = (smid >> 8) * 32
        key = (names.get(meta, hex(meta)), blocks, threads)
        group = cells[key]
        group.append((a, b, smid & 255, idx))
        if len(group) == blocks:
            item = measure(group, sms, threads)
            if item:
                stats[key].append(item)
            group.clear()
    if any(cells.values()):
        raise ValueError("incomplete grids")
    out = csv.writer(sys.stdout)
    out.writerow("kernel blocks threads launches span_us sms active_sm_pct cta_us dispatch_us drain_us est_warps_pct".split())
    for key, values in sorted(stats.items(), key=lambda kv: -len(kv[1]) * median(t[0] for t in kv[1])):
        out.writerow([*key, len(values), *(round(median(nums), 3) for nums in zip(*values))])


if __name__ == "__main__":
    summarize(sys.argv[1])
