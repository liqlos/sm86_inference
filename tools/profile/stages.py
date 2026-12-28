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


def gaps(intervals, start, end):
    for a, b in sorted(intervals):
        if a > start:
            yield start, a
        start = max(start, b)
    if start < end:
        yield start, end


def gap_report(db, phase, start, end, idle, events, writer):
    # A runtime call can overlap GPU work or another CPU thread. Count the
    # intersection with the device gaps only, once per kind of API.
    def overlap(spans):
        return coverage(spans) + coverage(idle) - coverage(spans + idle)

    steps = [(a, b) for label, a, b in events if label.startswith("step_batch-")]
    begins = [(a, b) for label, a, b in events if label == "start_begin"]
    runtime = list(
        db.execute(
            """SELECT s.value, r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r
           JOIN StringIds s ON s.id=r.nameId
           WHERE r.start < ? AND r.end > ? AND
           (s.value LIKE 'cudaGraphLaunch%' OR s.value LIKE 'cudaMemcpyAsync%')""",
            (end, start),
        )
    )
    durations = [
        end - start,
        coverage(idle),
        overlap(steps),
        overlap(begins),
        coverage([(a, b) for a, b in idle if b - a >= 100000]),
    ]
    for prefix in ("cudaGraphLaunch", "cudaMemcpyAsync"):
        durations.append(
            overlap([(a, b) for name, a, b in runtime if name.startswith(prefix)])
        )
    writer.writerow([phase, *[round(t / 1e6, 4) for t in durations]])


def report(db, ranges, events, show_gaps, graph_trace):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if show_gaps:
        writer.writerow(
            "phase span_ms neither_ms in_step_ms in_start_ms gaps_ge_100us_ms graph_launch_ms memcpy_async_ms".split()
        )
    else:
        writer.writerow(
            "phase span_ms gpu0_ms gpu1_ms both_ms neither_ms copy_only_ms device operation calls sum_ms bytes".split()
        )
    for phase, start, end in ranges:
        if show_gaps and not phase.startswith("wave-"):
            continue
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
        if show_gaps:
            if graph_trace:
                for dev, a, b in db.execute(
                    """SELECT deviceId, start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE
                       WHERE start < ? AND end > ?""",
                    (end, start),
                ):
                    intervals[dev].append((max(start, a), min(end, b)))
            idle = list(gaps(intervals[0] + intervals[1], start, end))
            gap_report(db, phase, start, end, idle, events, writer)
            continue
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
    parser.add_argument(
        "--gaps",
        action="store_true",
        help="Report intersections of two-GPU gaps and PP host ranges",
    )
    parser.add_argument(
        "--clip-tail",
        action="store_true",
        help="End the final PP wave at the last recorded kernel or copy for an incomplete CUDA capture",
    )
    args = parser.parse_args()
    db = sqlite3.connect(args.trace.resolve().as_uri() + "?mode=ro", uri=True)
    graph_trace = db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'"
    ).fetchone()
    if graph_trace and not args.gaps:
        parser.error(
            "Graph envelopes only support --gaps. Use node tracing for kernel costs."
        )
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
    if args.clip_tail:
        if graph_trace:
            cutoff = db.execute("""SELECT min(t) FROM (
                SELECT max(end) AS t FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE
                GROUP BY deviceId)""").fetchone()[0]
        else:
            cutoff = db.execute("""SELECT max(t) FROM (
                SELECT max(end) AS t FROM CUPTI_ACTIVITY_KIND_KERNEL
                UNION ALL SELECT max(end) FROM CUPTI_ACTIVITY_KIND_MEMCPY)""").fetchone()[
                0
            ]
        label, start, end = ranges[-1]
        if not label.endswith("-drain") or cutoff <= start:
            raise ValueError("Expected capture to end in the last PP drain")
        ranges[-1] = label, start, min(end, cutoff)
    report(db, ranges, events, args.gaps, graph_trace)


if __name__ == "__main__":
    main()
