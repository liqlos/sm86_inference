"""Eight-way Qwen4 PP replay with live continuations, forks and parent recovery.

Use the native server on PYTHONPATH. The input is a private JSON array of
[wave, token_ids, affinity, hint] records. Keep it and output IDs in build/.
Run from the lab root with MODEL, QE_LIB, RUN and CASES in the environment.
"""

import json
import os
from pathlib import Path
from time import perf_counter as now

from engine import Engine
from p0_direct import make_optional_readers


def run_wave(e, draft, name, mode, p, inputs, rep):
    print("BEGIN", mode, p, rep, flush=True)
    archive = []
    if mode.startswith("idle") and p:
        for _ in range(512):
            t = now()
            rc = e.archive_more(64 << 20)
            archive.append(now() - t)
            if rc:
                break
        assert rc == 1
    info = e.pool_info(False)
    rows = {}
    slots = []
    start = now()
    for ids, aff, hint in inputs:
        t = now()
        s = e.start_begin(ids, k=1, affinity=aff, hint=hint)
        b = now()
        e.set_sampling(0, seed=1234)
        while not e.prefill_more(2048, s):
            pass
        first, reuse, s = e.start_finish(s)
        e.set_ignore_eos(s, True)
        e.set_limit(s, 511)
        assert s not in rows
        rows[s] = dict(
            length=len(ids),
            tokens=[first],
            cached=reuse,
            before=draft(s),
            begin=b - t,
            ttft=now() - start,
        )
        slots.append(s)
    t = now()
    steps = []
    while slots:
        assert len(steps) < 10000
        batch = e.step_batch(slots)
        steps.append([len(r) for r in batch])
        for s, r in zip(slots.copy(), batch):
            rows[s]["tokens"].extend(r)
            if len(rows[s]["tokens"]) >= 512:
                assert len(rows[s]["tokens"]) == 512
                rows[s]["after"] = draft(s)
                e.release(s)
                slots.remove(s)
    end = now()
    out = list(rows.values())
    stats = dict(
        mode=mode,
        rep=rep,
        wave=p,
        slots=len(e.slots),
        pool=e.pool_tokens,
        prompt=sum(r["length"] for r in out),
        cached=sum(r["cached"] for r in out),
        evict=e.pool_info(False)["events"]["evict"] - info["events"]["evict"],
        idle=sum(archive),
        max_chunk=max(archive, default=0),
        begin=sum(r["begin"] for r in out),
        admit=t - start,
        decode=end - t,
    )
    Path(f"build/{name}-{rep}-{mode}-{p}.json").write_text(
        json.dumps(dict(rows=out, steps=steps, stats=stats))
    )
    print("RESULT", json.dumps(stats), flush=True)
    return out


def continue_from(inputs, rows, suffixes):
    return [
        (ids + row["tokens"] + suffix, aff, hint)
        for (ids, aff, hint), row, suffix in zip(inputs, rows, suffixes, strict=True)
    ]


def main():
    name = os.environ["RUN"]
    data = json.loads(Path("build/long-private.json").read_text())
    waves = [
        sorted([x[1:] for x in data if x[0] == p], key=lambda x: len(x[0]))
        for p in range(3)
    ]
    assert all(len(x) == 8 for x in waves)
    for prev, follow in zip(waves, waves[1:]):
        assert all(x[0] == y[0][:-29] and x[1:] == y[1:] for x, y in zip(prev, follow))
    e = Engine(
        os.environ["MODEL"],
        devices="0,1",
        max_t=int(os.environ["FLASH_KV_POOL_TOKENS"]),
        lib_path=os.environ["QE_LIB"],
    )
    try:
        draft = make_optional_readers(e)["draft_stats"]
        print("LOADED", len(e.slots), e.pool_tokens, flush=True)
        for rep, mode in enumerate(os.environ["CASES"].split(",")):
            assert mode in ("fork", "live", "idlefork", "idlelive", "return")
            e.reset()
            inputs = waves[0]
            for p in range(3):
                rows = run_wave(e, draft, name, mode, p, inputs, rep)
                if p == 0:
                    original = rows
                if p == 2:
                    break
                if mode == "return" and p == 1:
                    inputs = continue_from(
                        waves[0], original, [x[0][-29:] for x in waves[1]]
                    )
                elif mode.endswith("live"):
                    inputs = continue_from(
                        inputs, rows, [x[0][-29:] for x in waves[p + 1]]
                    )
                else:
                    inputs = waves[p + 1]
    finally:
        e.close()


if __name__ == "__main__":
    main()
