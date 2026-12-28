"""Fit step time and progress during neighbouring prefill from parallel-*.times and .jsonl logs."""
import datetime
import itertools
import json
import re
import sys
from pathlib import Path


def requests(path):
    rows, steps, prompt = [], None, None
    for line in path.read_text().splitlines():
        if "SpecDecoding" in line and (m := re.search(r"(\d+) steps\)", line)):
            steps = int(m[1])
        m = re.search(r"(prompt )?eval time =\s+([.\d]+) ms /\s+(\d+) tokens", line)
        if not m:
            continue
        seconds, tokens = float(m[2]) / 1000, int(m[3])
        if m[1]:
            prompt = (seconds, tokens)
            continue
        if prompt and prompt[1] > 1000:
            stamp = re.sub(r"(\.\d{6})\d*Z", r"\1+00:00", line.split()[0])
            end = datetime.datetime.fromisoformat(stamp).timestamp()
            rows.append(dict(start=end - seconds, end=end, prefill=prompt[0], steps=steps or tokens - 1))
        steps = prompt = None
    return rows


def segments(group):
    prefills = [(r["start"] - r["prefill"], r["start"]) for r in group]
    times = sorted({t for r in group for t in (r["start"], r["end"], r["start"] - r["prefill"])})
    for a, b in zip(times, times[1:]):
        middle = (a + b) / 2
        active = [i for i, r in enumerate(group) if r["start"] < middle < r["end"]]
        if active:
            yield b - a, active, any(x < middle < y for x, y in prefills)


def main():
    for arg in sys.argv[1:]:
        path = Path(arg)
        rows, groups = requests(path.with_suffix(".times")), []
        for line in path.read_text().splitlines():
            n = json.loads(line)["n"]
            groups.append(rows[:n])
            rows = rows[n:]
        plans = [(g, list(segments(g))) for g in groups]
        best = None
        for base, slope, share in itertools.product((x / 4 for x in range(10, 33)), (x / 20 for x in range(6, 61)),
                                                    (x / 10 for x in range(11))):
            error = 0
            for group, plan in plans:
                progress = [0.0] * len(group)
                for length, active, busy in plan:
                    for i in active:
                        progress[i] += length * (share if busy else 1) * 1000 / (base + slope * len(active))
                error += sum((p / r["steps"] - 1) ** 2 for p, r in zip(progress, group))
            if best is None or error < best[0]:
                best = error, base, slope, share
        error, base, slope, share = best
        print(path.stem, f"step_ms={base:.2f}+{slope:.2f}*sessions", f"prefill_share={share:.1f}",
              f"rms_error={100 * (error / sum(map(len, groups))) ** .5:.1f}%")
        for group, plan in plans:
            busy = sum(length for length, _, b in plan if b)
            print(f"  sessions={len(group)} generation_s={sum(p[0] for p in plan):.1f} with_prefill_s={busy:.1f}")


if __name__ == "__main__":
    main()
