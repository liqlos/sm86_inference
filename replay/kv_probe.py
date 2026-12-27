"""Audit TP1 KV bytes and estimate space for a simple reversible exponent code. No model data in the report."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from decode import Engine, require
from sweep import config


def unpack(x, key):
    pair = x.view("<u2")
    a = ((pair >> 7) & 127) | ((pair >> 8) & 128)
    b = (pair & 127) | ((pair >> 7) & 128)
    if key:
        shape = (*x.shape[:-1], 16, 8)
        out = np.concatenate((a.reshape(shape), b.reshape(shape)), axis=-1)
    else:
        out = np.stack((a, b), axis=-1)
    return out.reshape(x.shape).astype(np.uint8)


def profile(x):
    exp = (x >> 3) & 15
    channels = np.arange(512)
    train = exp[:1024].reshape(-1, 512).astype(np.int32)
    test = exp[1024:].reshape(-1, 512)
    freq = np.bincount(((channels * 16) + train).ravel(), minlength=8192).reshape(-1, 16)
    rank = np.argsort(np.argsort(-freq, axis=1, kind="stable"), axis=1)[channels, test]
    result = {}
    for n in (2, 3):
        miss = rank >= (1 << n) - 1
        result[f"escape{n}"] = round(float(miss.mean()), 6)
        for length in (1, 4, 16):
            # A head record has sign, mantissa and n-bit code, plus 4 bits per escape.
            # Optimistic bound: the smaller of raw and 16-byte aligned record. No offset table.
            escapes = miss.reshape(-1, length, 2, 256).sum(axis=(1, 3))
            raw = length * 256
            size = np.minimum(raw, ((raw * (4 + n) + escapes * 4 + 127) // 128) * 16)
            result[f"bits{n}x{length}"] = round(float(size.mean() * 8 / raw), 5)
    return result


def inspect(e, n, paired, file, record):
    read = e.lib.sm86_kv_rows
    read.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 4
    block = 8192
    data = [np.empty((block, 2, 256), dtype=np.uint8) for _ in range(2)]
    scales = [np.empty((block, 2), dtype=np.float32) for _ in range(2)]
    addresses = [x.ctypes.data for x in data + scales]
    for li in range(3, 40, 4):
        digests = [hashlib.sha256() for _ in range(4)]
        sample = [[], []]
        for start in range(0, n, block):
            rows = min(block, n - start)
            require(read(e.h, li, start, rows, *addresses) == 512, "expected TP1 resident FP8")
            for j, array in enumerate(data + scales):
                x = array[:rows]
                if j < 2:
                    if paired:
                        x = unpack(x, j == 0)
                    for lo, hi in ((0, 1024), (n - 4096, n)):
                        if start < hi and start + rows > lo:
                            sample[j].append(x[max(0, lo - start):hi - start].copy())
                else:
                    require(np.isfinite(x).all() and (x > 0).all(), "invalid scales")
                digests[j].update(x)
        for j, kind in enumerate(("K", "V", "KS", "VS")):
            if record:
                file.write(digests[j].digest())
            else:
                require(file.read(32) == digests[j].digest(), f"layer {li} {kind} differs")
            info = profile(np.concatenate(sample[j])) if j < 2 else {}
            print("KV", json.dumps(dict(layer=li, kind=kind, length=n, verified=not record,
                                        paired=paired, bytes=n * (512 if j < 2 else 8), **info)), flush=True)
    if not record:
        require(not file.read(1), "partial reference")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--paired", action="store_true")
    p.add_argument("--arm", default="stock")
    args = p.parse_args()
    os.umask(0o077)
    data = json.loads(args.trace.read_bytes())
    ids = data["initial"]
    require(len(ids) >= 5120, "insufficient positions")
    e = Engine(os.environ["MODEL"], devices="0", max_t=data["pool"])
    try:
        require(e.lib.sm86_arm(config(args.arm, 1, 0)) == 0, "selector")
        e.set_sampling(0.0, seed=13)
        first, cached, slot = e.start(ids, k=0, affinity=1001)
        require(first >= 0 and slot >= 0 and cached == 0, "expected fresh prefill")
        try:
            with args.reference.open("xb" if args.record else "rb") as file:
                inspect(e, len(ids), args.paired, file, args.record)
        finally:
            e.release(slot)
    finally:
        e.close()


if __name__ == "__main__":
    main()
