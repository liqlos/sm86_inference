import argparse
import ctypes as C
import json
import os
import random
import struct
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from app import Template
from decode import Engine, require
from sweep import config


CASES = {
    "pp16": ([16384], [32]),
    "pp64": ([65536], [32]),
    "code16": ([16384], [1024]),
    "code64": ([65536], [1024]),
    "code96": ([98304], [1024]),
    "pair": ([8192, 32768], [512, 1024]),
    "mix": ([4096, 8192, 12288, 16384, 18432, 22528], [512, 768, 1024, 640, 384, 896]),
    "six": ([12288] * 6, [768] * 6),
    "eight": ([8192] * 8, [768] * 8),
}

TASKS = [
    ("src/flash/flash_kernels.cuh", "Explain the memory access patterns in this CUDA inference code. Walk through the warp mapping and design three experiments that can distinguish memory latency from throughput limits."),
    ("server/engine.py", "Составь тесты жизненного цикла слотов. Проверь состояние после отмены prefill, повторного запроса и смены набора активных сессий. Покажи реалистичные примеры на Python."),
    ("src/kernels/gemv.cu", "Review the matrix kernels. Build a table of the layouts, alignment requirements, data types and reduction order. Show how to validate the results on odd batch sizes."),
    ("server/app.py", "Read these server sources. Write an integration-test plan for several assistants using tools in the same process. Include example requests, expected stream events and error handling."),
    ("src/flash/flash_capi.cpp", "Разбери расположение состояния и кеша префиксов в движке. Как проверить, что завершение или отмена диалога не влияет на другие запросы? Ответь со ссылками на имена функций."),
    ("src/flash/flash_pfq.cuh", "Document the prefill implementation for a CUDA engineer. Explain which quantities are converted to integer representations, when rounding takes place and how the scales are applied."),
    ("src/flash/flash.h", "Trace ownership of device allocations and describe how to budget memory for multi-user inference. Give examples for one and six requests."),
    ("server/think_budget.py", "Describe the states of the reasoning budget implementation and produce parameterized test cases for transitions near the limit."),
]


def inputs(case, variant):
    model = Path(os.environ["MODEL"])
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    template = Template(model / "chat_template.jinja")
    root = Path(__file__).resolve().parents[1] / "build/engine"
    lens, budgets = CASES[case]
    arrays = []
    for j, n in enumerate(lens):
        path, task = TASKS[(j + variant) % len(TASKS)]
        system = "You are a software engineer reviewing repository excerpts. Cite relevant functions and state your assumptions."
        text = (root / path).read_text()
        if len(text) < n * 6:
            text += "\n\n" + (root / "src/flash/flash_kernels.cuh").read_text()
        text = text.replace("<|", "< |")
        def encode(body):
            prompt = template.render([dict(role="system", content=system),
                                      dict(role="user", content=f"{task}\n\nFile: {path}\n```\n{body}\n```\n{task}")],
                                     reasoning_effort="high")
            return tok.encode(prompt).ids
        code = tok.encode(text[:n * 7]).ids
        take = n - len(encode(""))
        require(len(code) >= take, path)
        start = max(0, min(len(code) - take, variant * 7901))
        ids = encode(tok.decode(code[start:start + take], skip_special_tokens=False))
        require(abs(len(ids) - n) < 32, f"{len(ids)} vs {n}")
        arrays.append(ids)
    stops = set(json.loads((model / "generation_config.json").read_text())["eos_token_id"])
    return arrays, budgets, stops


def run(engine, data, profile, scores=None):
    ids, caps, stops = data
    generated = [[] for _ in ids]
    active, reuse, first_ms, finished = {}, [], [], [0] * len(ids)
    by_size, latencies = {}, []
    rt = C.CDLL("libcudart.so.13")
    driver = C.CDLL("libcuda.so.1")
    engine.reset()
    require(rt.cudaDeviceSynchronize() == 0, "reset")
    if profile == "prefill":
        require(driver.cuProfilerStart() == 0, "start prefill")
    start = time.perf_counter_ns()
    try:
        for i, prompt in enumerate(ids):
            engine.set_sampling(0.0, seed=13 + i)
            token, cached, slot = engine.start(prompt, k=0, affinity=1 + i)
            engine.set_no_lookup(slot)
            if scores is not None:
                engine.mask_buffer(slot).fill(0xFFFFFFFF)
                engine.constrain(slot)
                engine.capture_logits(slot)
                require(engine.logits_batched(slot), "no batched logits")
            require(slot not in active and token >= 0, "invalid first token or slot")
            generated[i].append(token)
            active[slot] = i
            first_ms.append((time.perf_counter_ns() - start) / 1e6)
            reuse.append(cached)
        require(rt.cudaDeviceSynchronize() == 0, "prefill")
        prefill_end = time.perf_counter_ns()
        if profile == "prefill":
            require(driver.cuProfilerStop() == 0, "stop prefill")
        step = 0
        while active:
            if profile == "decode" and step == 32:
                require(driver.cuProfilerStart() == 0, "start decode")
            slots = list(active)
            now = time.perf_counter_ns()
            result = engine.step_batch(slots)
            end = time.perf_counter_ns()
            if profile == "decode" and step == 127:
                require(driver.cuProfilerStop() == 0, "stop decode")
            require(len(result) == len(slots) and all(len(r) == 1 for r in result), "invalid decode step")
            latencies.append((end - now) / 1e6)
            count, ns = by_size.get(len(slots), (0, 0))
            by_size[len(slots)] = count + 1, ns + end - now
            for slot, row in zip(slots, result):
                i = active[slot]
                if scores is not None:
                    ids64, vals, lse = engine.logits_top(slot, 0)
                    require(len(ids64) == len(vals) == 64, "need 64 candidates")
                    scores.extend(struct.pack("<ii", i, step))
                    scores.extend(ids64.tobytes())
                    scores.extend(vals.tobytes())
                    scores.extend(struct.pack("<d", lse))
                generated[i].append(row[0])
                if row[0] in stops or len(generated[i]) >= caps[i]:
                    finished[i] = (end - start) / 1e6
                    engine.release(slot)
                    del active[slot]
            step += 1
        require(rt.cudaDeviceSynchronize() == 0, "decode")
        finish = time.perf_counter_ns()
    finally:
        for slot in active:
            engine.release(slot)
    n = sum(map(len, generated))
    pp = (prefill_end - start) / 1e9
    dt = (finish - prefill_end) / 1e9
    info = dict(lengths=list(map(len, ids)), generated=list(map(len, generated)), cached=reuse,
                first_ms=first_ms, finished_ms=finished, pp_s=pp, decode_s=dt, total_s=pp+dt,
                prefill_tps=(sum(map(len, ids)) - sum(reuse)) / pp,
                decode_tps=(n - len(ids)) / dt, overall_tps=n / (pp + dt),
                step_ms=np.percentile(latencies, [50, 95, 99]).tolist(),
                batches={k: [count, ns / count / 1e6] for k, (count, ns) in by_size.items()})
    return generated, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=CASES)
    p.add_argument("arms", nargs="*")
    p.add_argument("--profile", choices=("prefill", "decode"))
    p.add_argument("--blocks", type=int, default=1)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--record", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    arms = args.arms or ["native"]
    data = inputs(args.case, args.variant)
    require(len(data[0]) <= int(os.environ["FLASH_MAX_SEQS"]), "need more slots")
    limit = lambda n: (n + 511) // 512 * 512
    rows = [limit(len(ids) + budget + 1) for ids, budget in zip(data[0], data[1])]
    if args.plan:
        print(args.case, list(map(len, data[0])), max(rows), sum(rows))
        return
    require(sum(rows) <= int(os.environ["FLASH_KV_POOL_TOKENS"]), "need more KV")
    require(not args.record or arms == ["native"], "record installed output")
    if args.scores:
        require(args.check and not args.record and not args.profile and args.blocks == 1,
                "use --scores with --check on a single validation pass")
    gold = json.loads(args.check.read_text()) if args.check else None
    rng = random.Random(1024)
    engine = Engine(os.environ["MODEL"], devices="0", max_t=max(rows))
    try:
        for block in range(args.blocks):
            order = list(range(len(arms)))
            if block > 0:
                rng.shuffle(order)
            for index in order:
                arm = arms[index]
                if arm != "native":
                    require(engine.lib.sm86_arm(config(arm, index + 1, 0)) == 0, "selector")
                scores = bytearray() if args.scores else None
                generated, info = run(engine, data, args.profile, scores)
                if "ptest1" in arm:
                    counts = (C.c_ulonglong * 16)()
                    require(engine.lib.sm86_pp_counts(counts) == 0, "prefill counters")
                    names = ("rows", "pgu", "pdn", "patt", "pjobs", "pidx", "phu")
                    checks = dict(zip(names, counts[:len(names)]))
                    print("PP_CHECK", arm, checks, counts[8:], flush=True)
                    require(all((k in arm) == bool(v) for k, v in checks.items()), "missing kernel check")
                    require(not any(counts[8:]), "prefill word mismatch")
                    info["compared_u32"] = checks
                if gold is None:
                    gold = generated
                    if args.record:
                        args.record.write_text(json.dumps(gold))
                elif generated != gold:
                    for i, (a, b) in enumerate(zip(generated, gold)):
                        if a == b:
                            continue
                        j = next((j for j, pair in enumerate(zip(a, b)) if pair[0] != pair[1]), min(len(a), len(b)))
                        raise ValueError(f"{arm} row {i} token {j} got {a[j:j+1]}, reference {b[j:j+1]}")
                    raise ValueError("different batch size")
                info.update(case=args.case, block=block, arm=arm, variant=args.variant,
                            output="checked" if args.check or generated is not gold else "reference")
                if args.scores:
                    count = sum(map(len, generated)) - len(generated)
                    require(len(scores) == 528 * count and count > 0, "incomplete score capture")
                    if arms == ["native"]:
                        args.scores.write_bytes(scores)
                    else:
                        ref = args.scores.read_bytes()
                        if ref != scores:
                            first = next((i for i, (a,b) in enumerate(zip(ref, scores)) if a != b), min(len(ref),len(scores)))
                            raise ValueError(f"score discrepancy at row {first//528}, byte {first%528}")
                    print("SCORES", json.dumps(dict(case=args.case, arm=arm, variant=args.variant, rows=count,
                                                  nbytes=len(scores), tokens="equal",
                                                  scores="reference" if arms == ["native"] else "equal")), flush=True)
                else:
                    print("LOAD", json.dumps(info), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
