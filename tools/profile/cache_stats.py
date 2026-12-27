"""Extract aggregate execution evidence from completed single-card gpuq replays."""
import csv
import json
from pathlib import Path
import re
import sys


def extract(path):
    log = path.read_text()
    def number(pattern):
        return re.search(pattern, log)[1]

    sessions = [json.loads(x[8:]) for x in log.splitlines() if x.startswith("SESSION {")]
    rows = [tuple(map(int, m)) for m in re.findall(
        r"expert cache: (\d+) decode steps, .*? decode \((\d+)/(\d+)\) .*? prefill \((\d+)/(\d+)\)", log)]
    # QEngine flushes counters at the next start, so the last turn is normally absent.
    host = int(number(r"device, (\d+) host-backed"))
    if (not rows and host) or any(x[0] != s["output"] - 1 for x, s in zip(rows, sessions)):
        raise ValueError(f"unmatched cache counters in {path}")
    steps, hits, reads, phits, preads = map(sum, zip(*rows)) if rows else (0,)*5
    base = sessions[0]
    gpu, power, free = re.search(r"(\d+), NVIDIA GeForce RTX 3090, 8.6, ([0-9.]+) W, .*?, (\d+) MiB", log).groups()
    library = re.search(r'QE_LIB="[^"]*/([\w.-]+\.so)"', path.with_name("command.sh").read_text())[1]
    return dict(job=path.parent.name, gpu=gpu, library=library, prompt=base["prompt"],
                graph_MB=number(r"expert budget: (\d+) MB per card for the cached CUDA graphs"), watts=power, free_MiB=free,
                link_GBs=number(r"host -> card link: ([0-9.]+) GB/s"), ready_s=number(r"qflash (\d+)s\] ready,"),
                vram_groups=number(r"(\d+) of 40960 routed groups on the device"),
                host_groups=host, logged_turns=len(rows), steps=steps,
                cold_reads=reads, misses=reads-hits, misses_per_step=round((reads-hits)/steps, 3) if steps else None,
                prefill_cache_reads=preads, prefill_cache_misses=preads-phits)


if __name__ == "__main__":
    rows = [extract(Path(p)) for p in sys.argv[1:]]
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
