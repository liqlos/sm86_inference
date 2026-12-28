"""Summarize two-device Nsight Systems CUDA activity inside NVTX ranges."""

import argparse
import csv
import sqlite3
import sys
from collections import Counter
from pathlib import Path


def coverage(intervals):
    """Return the union of half-open time intervals, including concurrent streams."""
    total = last = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return total


def report(db, ranges):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "phase span_ms gpu0_ms gpu1_ms both_ms neither_ms copy_only_ms device operation calls sum_ms bytes".split()
    )
    for phase, start, end in ranges:
        intervals = [[], []]
        kernels = []
        costs, sizes, counts = Counter(), Counter(), Counter()
        for query in (
            """SELECT k.deviceId, s.value, k.start, k.end, NULL
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id""",
            """SELECT k.deviceId, s.label, k.start, k.end, k.bytes
               FROM CUPTI_ACTIVITY_KIND_MEMCPY k JOIN ENUM_CUDA_MEMCPY_OPER s ON k.copyKind=s.id""",
        ):
            for dev, op, a, b, size in db.execute(
                query + " WHERE k.start < ? AND k.end > ?", (end, start)
            ):
                lo, hi = max(start, a), min(end, b)
                intervals[dev].append((lo, hi))
                costs[dev, op] += hi - lo
                counts[dev, op] += 1
                if size is None:
                    kernels.append((lo, hi))
                else:
                    sizes[dev, op] += size
        union = coverage(intervals[0] + intervals[1])
        g0, g1 = map(coverage, intervals)
        span = end - start
        durations = (
            span,
            g0,
            g1,
            g0 + g1 - union,
            span - union,
            union - coverage(kernels),
        )
        times = [round(t / 1e6, 4) for t in durations]
        for key, ns in costs.most_common():
            if sizes[key] or ns >= span / 1000:
                writer.writerow(
                    [phase, *times, *key, counts[key], round(ns / 1e6, 4), sizes[key]]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
    events = list(
        db.execute("""SELECT text, start, end FROM NVTX_EVENTS
                                WHERE end > start AND text IS NOT NULL ORDER BY start""")
    )
    ranges = []
    for name, a, b in events:
        if name.startswith(("prefill-", "decode-")) or name in ("load", "__init__"):
            ranges.append((name, a, b))
        elif name.startswith("wave-"):
            finish = [
                y for label, x, y in events if label == "start_finish" and a <= x < b
            ]
            if not finish:
                raise ValueError(f"No admissions in {name}")
            ranges.extend(
                [
                    (name + "-admission", a, max(finish)),
                    (name + "-drain", max(finish), b),
                ]
            )
    if not ranges:
        raise ValueError("Missing workload NVTX ranges")
    report(db, ranges)


if __name__ == "__main__":
    main()
