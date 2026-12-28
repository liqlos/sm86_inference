"""Estimate history-lookup drafting on recorded turns. Prints aggregates only, never tokens."""
import argparse
import csv
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

GRAM = 8
MATCH_CAP = 32
FAST = (4.3, 0.63)
STOCK = (5.5, 0.95)


def step_ms(rows, fast_rows):
    base, slope = FAST if rows <= fast_rows else STOCK
    return base + slope * rows


def turns(data):
    openings = [data["initial"][len(data["initial"]) - data["opening_addition"]:]] + data["inc"]
    for opening, recorded in zip(openings, data["history"]):
        if recorded[:len(opening)] != opening:
            raise ValueError("recorded turn does not start with its input")
        yield recorded[len(opening):]


def simulate(data, minimum, limit, quantum, acceptance, seed=1):
    rng = random.Random(seed)
    ids, index = [], {}

    def add(tokens):
        for token in tokens:
            ids.append(token)
            if len(ids) >= GRAM:
                index.setdefault(tuple(ids[-GRAM:]), []).append(len(ids) - 1)

    def match():
        best = (0, -1)
        for j in index.get(tuple(ids[-GRAM:]), [])[:-1]:
            length = 0
            while length < MATCH_CAP and j >= length and ids[j - length] == ids[-1 - length]:
                length += 1
            best = max(best, (length, j))
        return best

    add(data["initial"])
    out = dict(tokens=0, mtp_steps=0, lookup_tokens=0, proposed=0, accepted=0, rows={})
    for turn, answer in enumerate(turns(data)):
        at = 0
        while at < len(answer):
            length, j = match()
            left = len(answer) - at
            drafts = min(limit, len(ids) - 1 - j, left - 1) // quantum * quantum if length >= minimum else 0
            if drafts > 1:
                good = 0
                while good < drafts and ids[j + 1 + good] == answer[at + good]:
                    good += 1
                advance = good + 1
                out["rows"][drafts + 1] = out["rows"].get(drafts + 1, 0) + 1
                out["proposed"] += drafts
                out["accepted"] += good
                out["lookup_tokens"] += advance
            else:
                out["mtp_steps"] += 1
                advance = min(left, 1 + (rng.random() < acceptance))
            add(answer[at:at + advance])
            at += advance
        out["tokens"] += len(answer)
        if turn < len(data["inc"]):
            add(data["inc"][turn])
    return out


def summarize(result, acceptance, output, visible, fast_rows=8):
    base = result["tokens"] / (1 + acceptance) * step_ms(2, fast_rows)
    new = result["mtp_steps"] * step_ms(2, fast_rows)
    new += sum(count * step_ms(rows, fast_rows) for rows, count in result["rows"].items())
    hidden = max(0.0, output / max(1, visible) - 1) * base
    return dict(tokens=result["tokens"], lookup_share=round(result["lookup_tokens"] / result["tokens"], 3),
                acceptance=round(result["accepted"] / max(1, result["proposed"]), 3),
                visible_speedup=round(base / new, 3),
                all_output_speedup=round((base + hidden) / (new + hidden), 3))


def job(args):
    path, minimum, limit, quantum, acceptance = args
    data = json.loads(path.read_text())
    result = simulate(data, minimum, limit, quantum, acceptance)
    row = dict(case=path.stem, minimum=minimum, drafts=limit, quantum=quantum)
    row.update(summarize(result, acceptance, sum(data["caps"][:len(data["history"])]),
                         sum(data["visible"][:len(data["history"])])))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", type=Path, nargs="+")
    p.add_argument("--acceptance", type=float, default=0.82, help="MTP draft acceptance outside matches")
    args = p.parse_args()
    settings = ((12, 8, 4), (12, 7, 7), (12, 4, 4))
    jobs = [(path, *setting, args.acceptance) for path in args.traces for setting in settings]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(job, jobs))
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
