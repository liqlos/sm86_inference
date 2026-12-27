"""Localize a prefill divergence with per-layer checksums. Not a bitwise acceptance test."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

import numpy as np

from decode import Engine, require
from sweep import config

FIELDS = ("R1", "inv1", "hh1", "inj1", "x1", "xh1", "mixer",
          "R2", "inv2", "hh2", "inj2", "x2", "xh2", "moe")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--record", action="store_true")
    p.add_argument("--arm", default="stock")
    p.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 64378])
    args = p.parse_args()
    os.umask(0o077)
    data = json.loads(args.trace.read_bytes())
    e = Engine(os.environ["MODEL"], devices="0", max_t=data["pool"])
    try:
        e.lib.sm86_stage_sums.argtypes = [C.c_void_p]
        e.lib.sm86_last_row.argtypes = [C.c_void_p] * 4
        stages = np.empty((40, len(FIELDS)), dtype=np.uint64)
        logits = np.empty(e.vocab(), dtype=np.float32)
        with args.reference.open("xb" if args.record else "rb") as f:
            for n in args.lengths:
                ids = data["initial"][:n]
                require(len(ids) == n, "short trace")
                e.reset()
                require(e.lib.sm86_arm(config(args.arm, 1, 0)) == 0, "selector")
                require(e.lib.sm86_stage_sums(stages.ctypes.data) == stages.size, "expected Q35")
                e.set_sampling(0.0, seed=13)
                first, cached, slot = e.start(ids, k=0, affinity=1001)
                try:
                    require(first >= 0 and slot >= 0 and cached == 0, "initial state")
                    e.lib.sm86_stage_sums(stages.ctypes.data)
                    require(np.any(stages, axis=1).all(), "inactive stage probe")
                    require(e.lib.sm86_last_row(e.h, None, logits.ctypes.data, None) == 8192, "head unavailable")
                    require(np.isfinite(logits).all() and np.ptp(logits) > 0, "invalid head")
                    result = dict(library=Path(os.environ["QE_LIB"]).name, n=n, arm=args.arm)
                    if args.record:
                        f.write(stages)
                        f.write(logits)
                    else:
                        ref = np.frombuffer(f.read(stages.nbytes), np.uint64).reshape(stages.shape)
                        row = np.frombuffer(f.read(logits.nbytes), np.uint32)
                        require(row.size == logits.size, "truncated reference")
                        diff = np.argwhere(stages != ref)
                        result.update(changed=len(diff), head=int(np.count_nonzero(row != logits.view(np.uint32))))
                        if len(diff):
                            layer = int(diff[0, 0])
                            result.update(layer=layer, fields=[FIELDS[k] for i, k in diff if i == layer])
                    print("STAGE", json.dumps(result), flush=True)
                finally:
                    e.release(slot)
            if not args.record:
                require(not f.read(1), "remaining reference data")
    finally:
        e.close()


if __name__ == "__main__":
    main()
