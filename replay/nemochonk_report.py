"""Summarize Mistral 5 benchmark files without publishing prompts or logits.

Run in the results directory: python /path/to/nemochonk_report.py sample:tf sample2:tf2
Use sample: for sample only, :tf for teacher-forced only, or tag for both.
"""
import csv
import math
import re
import sys
from pathlib import Path
from statistics import median

import numpy as np

NAMES = ("NARR", "CODE", "RU", "LONG")
ROWS, VOCAB = 128, 262144


def read_rows(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if not parts or parts[0] in rows:
            raise ValueError(f"empty or duplicate row in {path}")
        rows[parts[0]] = parts[1:]
    if len(rows) != 12:
        raise ValueError(f"expected 12 cases in {path}, found {len(rows)}")
    return rows


def sample(tag, reference):
    outputs = read_rows(tag + '.out')
    stats = read_rows(tag + '.stats')
    if outputs.keys() != stats.keys() or outputs.keys() != reference.keys():
        raise ValueError(f"case mismatch for {tag}")
    times, counts, rates = [], [], {n: [] for n in NAMES}
    matched = total = responses = 0
    for name, tokens in outputs.items():
        try:
            values = [int(t) for t in tokens]
            if not values:
                raise ValueError('empty output')
            t = float(stats[name][2] if len(stats[name]) > 2 else stats[name][1])
            if not math.isfinite(t) or t <= 0:
                raise ValueError('invalid timing')
        except (ValueError, IndexError) as exc:
            raise ValueError(f"invalid data in {tag}, case {name}") from exc
        ref = reference[name]
        matched += sum(a == b for a, b in zip(tokens, ref))
        total += max(len(tokens), len(ref))
        responses += tokens == ref
        if not name.startswith(('WARM', 'ARITH')):
            group = name.rstrip('0123456789')
            if group not in rates:
                raise ValueError(f"unknown case {name}")
            counts.append(len(values))
            times.append(t)
            rates[group].append(1000 * len(values) / t)
    if any(not values for values in rates.values()):
        raise ValueError(f"missing case group in {tag}")
    raw = Path(tag + '.log').read_text()
    cold = {int(card): int(count) for card, count in re.findall(
        r'card (\d+): (\d+) of 512 routed experts per layer in host RAM', raw)}
    if set(cold) != {0, 1}:
        raise ValueError(f"missing cold expert counts in {tag}.log")
    return [cold[0], cold[1], sum(counts), round(sum(times), 3),
            round(1000 * sum(counts) / sum(times), 3),
            *(round(median(rates[n]), 3) for n in NAMES),
            matched, total, round(matched / total, 8), responses, len(outputs)]


def teacher(tag, reference):
    argmax = identical = different = total = 0
    for name in NAMES:
        arrays = []
        for label in (reference, tag):
            path = Path(f'{name}.{label}.f32')
            if path.stat().st_size != ROWS * VOCAB * 4:
                raise ValueError(f"invalid file size: {path}")
            arrays.append(np.memmap(path, dtype='<f4', mode='r', shape=(ROWS, VOCAB)))
        for start in range(0, ROWS, 8):
            a, b = (np.asarray(x[start:start + 8]) for x in arrays)
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"non-finite logits: {name}, row {start}")
            neq = a.view('<u4') != b.view('<u4')
            different += int(np.count_nonzero(neq))
            identical += int(np.count_nonzero(~neq.any(axis=1)))
            argmax += int(np.count_nonzero(a.argmax(axis=1) == b.argmax(axis=1)))
            total += a.size
    return [argmax, ROWS * len(NAMES), identical, different, total]


def split(arg):
    if ':' in arg:
        a, b = arg.split(':', 1)
    else:
        a = b = arg
    if not a and not b:
        raise ValueError('empty tag')
    return a, b


def main():
    if len(sys.argv) < 2:
        raise ValueError(__doc__)
    tags = [split(s) for s in sys.argv[1:]]
    ref_sample, ref_tf = tags[0]
    ref = read_rows(ref_sample + '.out') if ref_sample else None
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow('sample_tag tf_tag cold_x16 cold_x4 tokens decode_ms decode_tps narr_tps code_tps ru_tps long_tps equal_tokens compared_tokens token_fraction equal_responses responses equal_argmax logit_rows bitwise_rows different_fp32 total_fp32'.split())
    for s, t in tags:
        if bool(s) != bool(ref_sample) or bool(t) != bool(ref_tf):
            raise ValueError('all sets must use the same sample and teacher-forced modes')
        w.writerow([s, t] + (sample(s, ref) if s else [''] * 14) + (teacher(t, ref_tf) if t else [''] * 5))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        sys.exit(1)
