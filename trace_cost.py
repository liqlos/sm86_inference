"""Per-phase costs from single-model Nsight Systems SQLite exports with --profile both."""
import argparse
import collections
import csv
from pathlib import Path
import sqlite3
import sys


def exclusive(rows):
    edges = []
    for name, start, end, *_ in rows:
        edges.extend(((start, 1, name), (end, -1, name)))
    active = collections.Counter()
    duration = collections.Counter()
    prev = 0
    for t, delta, name in sorted(edges):
        if len(active) == 1:
            duration[next(iter(active))] += t - prev
        active[name] += delta
        if not active[name]:
            del active[name]
        prev = t
    return duration


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    args = p.parse_args()
    conn = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
    sql = """select s.value, k.start, k.end, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start, k.end"""
    rows = list(conn.execute(sql))
    start = next(row[1] for row in rows if row[0] == "k_spec_rows_k0")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("phase", "kernel", "calls", "grids", "most_common", "threads",
                     "duration_us", "covered_us", "per_step_covered_us", "per_step_exclusive_us"))
    for phase in ("prefill", "decode"):
        subset = [r for r in rows if (r[1] < start) == (phase == "prefill")]
        alone = exclusive(subset)
        cursor = subset[0][1]
        cost = collections.defaultdict(int)
        duration = collections.defaultdict(int)
        configs = collections.defaultdict(collections.Counter)
        for name, a, b, gx, gy, gz, tx, ty, tz in subset:
            duration[name] += b - a
            cost[name] += max(0, b - max(cursor, a))
            configs[name][(gx, gy, gz, tx*ty*tz)] += 1
            cursor = max(cursor, b)
        steps = sum(configs["k_spec_rows_k0"].values()) if phase == "decode" else 1
        for name, ns in sorted(cost.items(), key=lambda row: -row[1]):
            cfg = configs[name]
            shape = cfg.most_common(1)[0][0]
            writer.writerow((phase, name, sum(cfg.values()), len(cfg), "x".join(map(str, shape[:3])), shape[3],
                             duration[name] / 1000, ns / 1000, round(ns / 1000 / steps, 4),
                             round(alone[name] / 1000 / steps, 4)))
        print(phase, steps, "kernel stream span ms", (cursor - subset[0][1]) / 1e6,
              "covered ms", sum(cost.values()) / 1e6, file=sys.stderr)


if __name__ == "__main__":
    main()
