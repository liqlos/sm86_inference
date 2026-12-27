"""Locate independent FFMA stretches like bank_timing in cuobjdump -sass."""
import argparse
import csv
import re
import subprocess
import sys

INS = re.compile(r"\s*/\*([a-f0-9]+)\*/\s+(.*?);")
FMA = re.compile(r"FFMA(?:\.FTZ)?\s+R(\d+), R(\d+), R(\d+), R(\d+)\s*")


def spans(stream):
    name = ""
    for line in stream:
        if "Function :" in line:
            if name:
                yield name, total, groups
            name = line.split("Function :")[1].strip()
            total, groups = 0, []
            reads, writes = set(), set()
            prev = -32
        if not name or "FFMA" not in line:
            continue
        ins = INS.match(line)
        if not ins:
            continue
        total += 1
        hit = FMA.fullmatch(ins[2])
        if not hit:
            continue
        pc = int(ins[1], 16)
        dst, x, y, z = map(int, hit.groups())
        inputs = {x, y, z}
        if pc != prev+16 or inputs & writes or dst in reads or dst in writes:
            reads, writes = set(), set()
            groups.append((pc, []))
        reads.update(inputs)
        writes.add(dst)
        prev = pc
        groups[-1][1].append("EeoO"[x%2+y%2+z%2] if len(inputs) == 3 else "-")
    if name:
        yield name, total, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sass")
    args = p.parse_args()
    with open(args.sass) as f:
        data = list(spans(f))
    demangled = subprocess.run(["cu++filt"], input="\n".join(x[0] for x in data) + "\n",
                               text=True, check=True, capture_output=True).stdout.splitlines()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("kernel", "ffma", "register_only", "same_parity", "max_span", "max_same_run",
                  "grouped_four", "majority_run", "pc", "pattern"))
    for (_, total, groups), full in zip(data, demangled, strict=True):
        if not total:
            continue
        name = re.sub(r"\((?:bool|int|unsigned int)\)", "", full).split("(")[0].removeprefix("void ")
        runs = [("".join(chunk), pc) for pc, chunk in groups]
        matches = [s for r, _ in runs for s in re.findall("E+|O+", r)]
        def longest(r):
            return max(map(len, re.findall("E+|O+", r)), default=0)
        pattern, at = max(runs, key=lambda r: (longest(r[0].upper()), longest(r[0]), len(r[0])),
                          default=("", 0))
        out.writerow((name, total, sum(len(r) for r, _ in runs), sum(map(len, matches)),
                      max((len(r) for r, _ in runs), default=0), max(map(len, matches), default=0),
                      sum(len(r) for r in matches if len(r) >= 4), longest(pattern.upper()), hex(at), pattern))


if __name__ == "__main__":
    main()
