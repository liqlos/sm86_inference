"""Report repeated generated 16-token windows without exposing IDs or their hashes."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("gold", type=Path, nargs="+")
args = p.parse_args()
for path in args.gold:
    outputs = [row["output"] for row in json.loads(path.read_bytes())]
    seen = set()
    total = unique = 0
    for row in outputs:
        windows = [tuple(row[i:i+16]) for i in range(len(row)-15)]
        total += len(windows)
        unique += len(set(windows))
        seen.update(windows)
    print(json.dumps(dict(reference=path.stem, turns=len(outputs), output=sum(map(len, outputs)),
                          positions=total, duplicate_within_reply=total-unique, duplicate_in_run=total-len(seen))))
