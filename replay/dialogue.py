import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from tokenizers import Tokenizer

from app import Template
from decode import Engine, require
from sweep import config
from workload import TASKS


FOLLOWUPS = (
    "Which finding is most likely to affect p95 latency? Explain the dependency chain and give a concrete measurement.",
    "Review the additional code below against your earlier findings. Identify incorrect assumptions and propose a focused fix.\n\n",
    "Write a regression test for the most important issue you identified. Explain the expected result.",
    "Now review the following related implementation. Compare its state and memory ownership with the earlier code and identify edge cases.\n\n",
    "Summarize the remaining risks in priority order and give a short rollout checklist.",
)


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def digest(ids):
    h = hashlib.blake2b(digest_size=20)
    for i in ids:
        h.update(int(i).to_bytes(4, "little", signed=False))
    return h.hexdigest()


def source_tokens(tok, root, count, offset):
    chunks = []
    paths = []
    total = 0
    for path, _ in TASKS:
        f = root / path
        if not f.is_file():
            continue
        text = f"\n\nFile: {path}\n```\n" + f.read_text().replace("<|", "< |") + "\n```\n"
        ids = tok.encode(text).ids
        chunks.extend(ids)
        paths.append(path)
        total += len(ids)
        if total >= count + offset:
            break
    require(total >= count + offset, f"need {count + offset} source tokens, found {total} in {root}")
    return chunks[offset:offset + count], paths


def initial_messages(tok, template, root, n, variant):
    body, paths = source_tokens(tok, root, n, variant * 4096)
    code = tok.decode(body, skip_special_tokens=False)
    question = TASKS[variant % len(TASKS)][1]
    return [
        {"role": "system", "content": "You are a software engineer reviewing an actual codebase. Cite functions and explain your assumptions."},
        {"role": "user", "content": f"{question}\n\nReview the following repository excerpts:\n{code}"},
    ], paths


def render(tok, template, messages):
    return tok.encode(template.render(messages, enable_thinking=False)).ids


def generate(engine, ids, affinity, cap, stops):
    engine.set_sampling(0.0, seed=13)
    begin = time.perf_counter_ns()
    first, cached, slot = engine.start(ids, k=0, affinity=affinity)
    first_at = time.perf_counter_ns()
    try:
        engine.set_no_lookup(slot)
        output = [first]
        while len(output) < cap and output[-1] not in stops:
            rows = engine.step_batch([slot])
            require(len(rows) == 1 and len(rows[0]) == 1, "expected one greedy token")
            output.append(rows[0][0])
        end = time.perf_counter_ns()
    finally:
        engine.release(slot)
    return output, cached, (first_at - begin) / 1e6, (end - first_at) / 1e6, (end - begin) / 1e6


def compare_ids(actual, expected, label):
    if actual == expected:
        return
    at = common_prefix(actual, expected)
    raise ValueError(f"{label} differs at token {at}, got {actual[at:at+1]}, expected {expected[at:at+1]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", default="native")
    p.add_argument("--record", type=Path)
    p.add_argument("--check", type=Path)
    p.add_argument("--input-tokens", type=int, default=32768)
    p.add_argument("--followups", type=int, choices=(3, 4, 5), default=4)
    p.add_argument("--extra-tokens", type=int, default=2048)
    p.add_argument("--output-tokens", type=int, default=256)
    p.add_argument("--variant", type=int, default=0)
    p.add_argument("--min-hit-ratio", type=float, default=0.9)
    p.add_argument("--source", type=Path)
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    require(not (args.record and args.check), "choose record or check")
    require(not args.record or args.arm == "native", "record with native library")
    require(args.input_tokens >= 32768 and args.extra_tokens > 0 and args.output_tokens > 0,
            "invalid context or output length")
    require(args.variant >= 0 and 0 < args.min_hit_ratio <= 1, "invalid variant or hit ratio")
    model = Path(os.environ["MODEL"])
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    template = Template(model / "chat_template.jinja")
    root = Path(__file__).resolve().parents[1]
    source = args.source or (root / "build/reference" if (root / "build/reference").is_dir() else root / "build/engine")
    messages, paths = initial_messages(tok, template, source, args.input_tokens, args.variant)
    initial = render(tok, template, messages)
    require(len(initial) >= 32768, "rendered prompt is shorter than 32k")
    extra = {}
    for turn in range(1, args.followups + 1):
        if turn % 2 == 0:
            n, _ = source_tokens(tok, source, args.extra_tokens, args.input_tokens + turn * args.extra_tokens + args.variant * 4096)
            extra[turn] = tok.decode(n, skip_special_tokens=False)
    follow = [FOLLOWUPS[i % len(FOLLOWUPS)] + extra.get(i + 1, "") for i in range(args.followups)]
    estimated = len(initial) + sum(len(tok.encode(x).ids) for x in follow) + (args.followups + 1) * (args.output_tokens + 512)
    max_t = ((estimated + 511) // 512) * 512
    if args.plan:
        print(json.dumps(dict(initial_tokens=len(initial), estimated_max_context=max_t, followups=args.followups,
                              sources=paths, extra_tokens=args.extra_tokens), ensure_ascii=False))
        return
    pool = int(os.environ["FLASH_KV_POOL_TOKENS"])
    require(max_t <= pool, "KV pool is smaller than the dialogue")
    gold = json.loads(args.check.read_text()) if args.check else None
    require(gold is None or len(gold) == args.followups + 1, "reference turn count")
    stops = json.loads((model / "generation_config.json").read_text())["eos_token_id"]
    stops = set(stops if isinstance(stops, list) else [stops])
    engine = Engine(str(model), devices="0", max_t=max_t)
    records = []
    try:
        engine.reset()
        if args.arm != "native":
            require(engine.lib.sm86_arm(config(args.arm, 1, 0)) == 0, "selector")
        previous = None
        for turn in range(args.followups + 1):
            ids = render(tok, template, messages)
            require(len(ids) + args.output_tokens <= max_t, "context exceeds allocation")
            expected = common_prefix(previous, ids) if previous is not None else 0
            if previous is not None:
                require(expected >= len(initial) - 64, "template rewrote the initial context")
            if gold is not None:
                require(gold[turn]["prompt_hash"] == digest(ids), f"turn {turn} prompt differs")
            output, cached, ttft, decode_ms, total_ms = generate(engine, ids, 1001, args.output_tokens, stops)
            require(0 <= cached <= len(ids), f"turn {turn} invalid cached prefix length {cached}")
            if turn:
                require(cached > 0 and cached >= expected * args.min_hit_ratio,
                        f"turn {turn} cache miss: reused {cached}, common prefix {expected}")
            if gold is not None:
                compare_ids(output, gold[turn]["output"], f"turn {turn} output")
            record = dict(turn=turn, prompt_tokens=len(ids), prompt_hash=digest(ids), output=output,
                          uncached_tokens=len(ids) - cached,
                          cached=cached, common_prefix=expected, ttft_ms=ttft, decode_ms=decode_ms, total_ms=total_ms)
            records.append(record)
            print("DIALOGUE", json.dumps({k: v for k, v in record.items() if k != "output"} |
                                        {"output_tokens": len(output), "cache_hit": cached > 0}, ensure_ascii=False), flush=True)
            previous = ids + output[:-1]
            if turn < args.followups:
                content_ids = output[:-1] if output[-1] in stops else output
                messages.append({"role": "assistant", "content": tok.decode(content_ids, skip_special_tokens=False)})
                messages.append({"role": "user", "content": follow[turn]})
        if args.record:
            args.record.write_text(json.dumps(records, ensure_ascii=False))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
