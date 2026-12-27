"""Join OpenCode usage with timestamped QEngine stats, without prompt text."""

import datetime
import json
import re
import sys
from pathlib import Path


def read(path):
    rows = []
    accepted = proposed = 0
    for line in path.read_text().splitlines():
        draft = re.search(r"MTP (\d+)/(\d+)", line)
        if draft:
            accepted, proposed = map(int, draft.groups())
        match = re.search(r"(prompt )?eval time =\s+([.\d]+) ms /\s+(\d+) tokens", line)
        if not match:
            continue
        seconds = float(match[2]) / 1000
        tokens = int(match[3])
        if match[1]:
            prompt = tokens
            continue
        end = datetime.datetime.fromisoformat(
            line.split()[0].replace("Z", "+00:00")
        ).timestamp()
        if prompt > 1000:
            rows.append(
                dict(
                    prompt=prompt,
                    tokens=tokens,
                    seconds=seconds,
                    finish=end,
                    accepted=accepted,
                    proposed=proposed,
                )
            )
        accepted = proposed = 0
    return rows


for arg in sys.argv[1:]:
    path = Path(arg)
    stats = read(path.with_suffix(".times"))
    for line in path.read_text().splitlines():
        trial = json.loads(line)
        n = trial["n"]
        if len(stats) < n:
            raise ValueError(f"{path}: missing QEngine stats for n={n}")
        group, stats = stats[:n], stats[n:]
        start = min(r["finish"] - r["seconds"] for r in group)
        end = max(r["finish"] for r in group)
        overlap = min(r["finish"] for r in group) - max(
            r["finish"] - r["seconds"] for r in group
        )
        rates = []
        unmatched = group.copy()
        for c in trial["rows"]:
            choices = [
                r
                for r in unmatched
                if r["tokens"] == c["tokens"]
                and r["prompt"] == c["prompt"] - c["cached"]
            ]
            assert len(choices) == 1, (arg, n, c, group)
            r = choices[0]
            unmatched.remove(r)
            rates.append(round(r["tokens"] / r["seconds"], 1))
        assert not unmatched and trial["total"] == sum(r["tokens"] for r in group)
        print(
            trial["mode"],
            n,
            round(trial["total"] / (end - start), 1),
            rates,
            "wall",
            round(trial["wall"], 1),
            "overlap",
            round(overlap, 1),
            "slots",
            max(x[0] for x in trial["samples"]),
            "MTP",
            sum(r["accepted"] for r in group),
            sum(r["proposed"] for r in group),
        )
    if stats:
        raise ValueError(f"{path}: unexpected extra QEngine stats")
