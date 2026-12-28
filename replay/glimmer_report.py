"""Summarize QEngine glimmer_run --many logs without storing generated text."""

import argparse
import csv
import re
import sys
from pathlib import Path

LINE = re.compile(
    r"(\d+) conversations at once: ([\d.]+) tok/s together, ([\d.]+) each; "
    r"([\d.]+) tokens and ([\d.]+) rows per step of ([\d.]+) ms \((\d+) steps\); hashes ([0-9a-f ]+)"
)
TIMING = re.compile(
    r"TIMING prefill_ms=([\d.]+) decode_ms=([\d.]+) "
    r"total_tokens=(\d+) group_e2e_tok_s=([\d.]+)"
)
BENCH = re.compile(r"BENCH repeat=(\d+) sessions=(\d+)")


def report(directory, ab):
    out = csv.writer(sys.stdout, lineterminator="\n")
    common = ["kind", "input_tokens", "sessions", "repeat"]
    if ab:
        out.writerow(
            [
                *common,
                "drafter",
                "active_group_tok_s",
                "prefill_ms",
                "decode_ms",
                "total_tokens",
                "e2e_group_tok_s",
                "input_tok_s",
                "full_decode_tok_s",
                "hashes",
            ]
        )
    else:
        out.writerow(
            [
                *common,
                "group_tok_s",
                "per_session_tok_s",
                "tokens_per_step",
                "rows_per_step",
                "step_ms",
                "steps",
                "hashes",
            ]
        )
    for path in sorted(directory.glob("*.log")):
        if not ab:
            name = re.fullmatch(r"(code|text)-(\d+)-(\d+)-(\d+)", path.stem)
            if not name:
                continue
            match = LINE.search(path.read_text())
            if not match or match[1] != name[3]:
                raise ValueError(f"Missing or inconsistent measurement in {path}")
            out.writerow([*name.groups(), *match.groups()[1:]])
            continue

        name = re.fullmatch(r"(code|text)(?:-(\d+))?-(off|on)", path.stem)
        if not name:
            continue
        length = int(name[2] or 512)
        contents = path.read_text()
        groups = LINE.findall(contents)
        timings = TIMING.findall(contents)
        trials = BENCH.findall(contents)
        if len(trials) != 9 or len(set(trials)) != 9:
            raise ValueError(f"Incomplete benchmark in {path}")
        for group, timing, (rep, count) in zip(groups, timings, trials, strict=True):
            n = int(count)
            if count != group[0] or n != len(group[-1].split()):
                raise ValueError(f"Wrong concurrency in {path}")
            prefill, decode, total, _ = timing
            input_rate = round(n * length * 1000 / float(prefill), 3)
            decode_rate = round((int(total) - n) * 1000 / float(decode), 3)
            out.writerow(
                [
                    name[1],
                    length,
                    n,
                    rep,
                    name[3],
                    group[1],
                    *timing,
                    input_rate,
                    decode_rate,
                    group[-1].strip(),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--ab", action="store_true", help="Read the glimmer-bench.patch runner logs"
    )
    args = parser.parse_args()
    report(args.directory, args.ab)
