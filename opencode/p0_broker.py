"""HTTP/broker P0 runner for simultaneous, staggered, and prefix_reuse scenarios.

Sends deterministic p0-coding-v1 requests directly to /v1/chat/completions
without OpenCode CLI metadata, tools, or background title calls. Keys every
measurement by explicit request_id (no prompt/token count log joining) and
emits unified sm86.p0_run.v1 JSONL records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "replay") not in sys.path:
    sys.path.insert(0, str(ROOT / "replay"))

from p0_fixture import DEFAULT_MANIFEST, load_fixture, reconstruct_messages  # noqa: E402

SCHEMA = "sm86.p0_run.v1"
BROKER_SCENARIOS = ("simultaneous", "staggered", "prefix_reuse")
ARMS = ("native_step", "native_step_batch", "fast_step_batch")


def make_request_id(
    scenario: str, tier: str, arm: str, k: int, n: int, repeat: int, order: int, task_id: str
) -> str:
    return f"broker:{scenario}:{tier}:{arm}:k{k}:n{n}:r{repeat}:s{order}:{task_id}"


def post_stream(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    request_id: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    ignore_eos: bool,
    timeout_s: float,
    context_window: int | None = None,
    clock_ns: Any = time.perf_counter_ns,
) -> dict[str, Any]:
    """Send one streaming chat completion and measure exact SSE chunk timestamps."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    headers = {"Content-Type": "application/json", "X-Request-Id": request_id}
    if context_window is not None:
        headers["X-Context-Window"] = str(context_window)

    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        json.dumps(payload).encode("utf-8"),
        headers,
    )
    dispatch_ns = clock_ns()
    first_ns: int | None = None
    prev_ns: int | None = None
    last_ns: int | None = None
    itl_ms: list[float] = []
    usage: dict[str, Any] = {}
    digest = hashlib.sha256()

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            if not raw_line.startswith(b"data:"):
                continue
            body = raw_line[5:].strip()
            if not body or body == b"[DONE]":
                continue
            obj = json.loads(body)
            if "error" in obj:
                raise RuntimeError(f"{request_id}: server error {obj['error']}")
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                delta = choice.get("delta", {})
                piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if piece:
                    now_ns = clock_ns()
                    if first_ns is None:
                        first_ns = now_ns
                    else:
                        assert prev_ns is not None
                        itl_ms.append((now_ns - prev_ns) / 1e6)
                    prev_ns = now_ns
                    last_ns = now_ns
                    digest.update(piece.encode("utf-8"))

    end_ns = clock_ns()
    if not usage:
        raise RuntimeError(f"{request_id}: missing SSE usage object")
    if first_ns is None or last_ns is None:
        first_ns = last_ns = end_ns

    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    )
    return {
        "dispatch_ns": dispatch_ns,
        "first_ns": first_ns,
        "last_ns": last_ns,
        "end_ns": end_ns,
        "ttft_ms": (first_ns - dispatch_ns) / 1e6,
        "e2e_ms": (last_ns - dispatch_ns) / 1e6,
        "itl_ms": itl_ms,
        "prompt_tokens": int(usage["prompt_tokens"]),
        "cached_tokens": cached_tokens,
        "output_tokens": int(usage["completion_tokens"]),
        "output_sha256": digest.hexdigest(),
    }


def run_broker_trial(
    manifest: dict[str, Any],
    messages_by_task: dict[str, list[dict[str, str]]],
    *,
    base_url: str,
    model: str,
    scenario: str,
    tier: str,
    arm: str,
    k: int,
    n: int,
    repeat: int,
    order_label: str,
    stop_policy: str,
    timeout_s: float = 240.0,
    context_window: int | None = None,
    clock_ns: Any = time.perf_counter_ns,
    sleep_fn: Any = time.sleep,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one P0 HTTP/broker trial and return unified JSONL records."""
    if scenario not in BROKER_SCENARIOS:
        raise ValueError(f"unsupported broker scenario: {scenario}")
    if arm not in ARMS:
        raise ValueError(f"unsupported arm: {arm}")

    entry = manifest["scenarios"][scenario][tier][str(n)]
    reqs = entry["requests"]
    ignore_eos = stop_policy == "ignore_eos_to_max_tokens"
    sampling = manifest["sampling"]
    seed_base = int(sampling["seed"])

    warmup_cached: int | None = None
    if scenario == "prefix_reuse":
        warm_task = reqs[0]["task_id"]
        warm = post_stream(
            base_url,
            model,
            messages_by_task[warm_task],
            request_id=f"broker:warmup:{tier}:{arm}:k{k}:n{n}:r{repeat}:{warm_task}",
            max_tokens=1,
            temperature=0.0,
            seed=seed_base,
            ignore_eos=True,
            timeout_s=timeout_s,
            context_window=context_window,
            clock_ns=clock_ns,
        )
        warmup_cached = warm["cached_tokens"]

    barrier = threading.Barrier(n) if scenario in ("simultaneous", "prefix_reuse") else None
    results: dict[int, dict[str, Any]] = {}
    errors: list[Exception] = []
    lock = threading.Lock()
    t0_ref: list[int | None] = [None]

    def get_t0(now_ns: int) -> int:
        with lock:
            if t0_ref[0] is None:
                t0_ref[0] = now_ns
            return t0_ref[0]

    def worker(req: dict[str, Any]) -> None:
        idx = req["order"]
        task_id = req["task_id"]
        req_id = make_request_id(scenario, tier, arm, k, n, repeat, idx, task_id)
        try:
            if barrier is not None:
                barrier.wait()
                get_t0(clock_ns())
            elif req["arrival_ms"] > 0:
                get_t0(clock_ns())
                sleep_fn(req["arrival_ms"] / 1000.0)
            else:
                get_t0(clock_ns())
            res = post_stream(
                base_url,
                model,
                messages_by_task[task_id],
                request_id=req_id,
                max_tokens=int(req["max_tokens"]),
                temperature=float(sampling["temperature"]),
                seed=seed_base + idx,
                ignore_eos=ignore_eos,
                timeout_s=timeout_s,
                context_window=context_window,
                clock_ns=clock_ns,
            )
            with lock:
                t0 = t0_ref[0] if t0_ref[0] is not None else res["dispatch_ns"]
                results[idx] = {
                    "type": "request",
                    "request_id": req_id,
                    "source": "broker",
                    "scenario": scenario,
                    "tier": tier,
                    "arm": arm,
                    "k": k,
                    "n": n,
                    "repeat": repeat,
                    "order": order_label,
                    "task_id": task_id,
                    "admission_index": idx,
                    "arrival_ms": req["arrival_ms"],
                    "prompt_tokens": res["prompt_tokens"],
                    "cached_tokens": res["cached_tokens"],
                    "expected_cached_tokens": int(req["expected_cached_tokens"]),
                    "output_tokens": res["output_tokens"],
                    "queue_wait_ms": None,
                    "prefill_wait_ms": None,
                    "ttft_ms": round(res["ttft_ms"], 4),
                    "itl_ms": [round(x, 4) for x in res["itl_ms"]],
                    "itl_basis": "sse_chunk",
                    "e2e_ms": round(res["e2e_ms"], 4),
                    "dispatch_offset_ms": round((res["dispatch_ns"] - t0) / 1e6, 4),
                    "first_offset_ms": round((res["first_ns"] - t0) / 1e6, 4),
                    "last_offset_ms": round((res["last_ns"] - t0) / 1e6, 4),
                    "active_segments": None,
                    "verify_rows": None,
                    "selected_path": "step" if (arm == "native_step" and n == 1) else "step_batch",
                    "draft_ms": None,
                    "verify_ms": None,
                    "expert_misses": None,
                    "pcie_h2d_bytes": None,
                    "accepted_drafts": None,
                    "proposed_drafts": None,
                    "output_sha256": res["output_sha256"],
                    "logit_row_sha256": None,
                }
        except Exception as exc:  # pragma: no cover - surfaced below
            with lock:
                errors.append(exc)

    with ThreadPoolExecutor(max_workers=n) as pool:
        list(pool.map(worker, reqs))
    if errors:
        raise errors[0]

    trial_end_ns = clock_ns()
    t0_final = t0_ref[0] if t0_ref[0] is not None else trial_end_ns
    ordered = [results[req["order"]] for req in reqs]
    run_header = {
        "type": "run",
        "schema": SCHEMA,
        "source": "broker",
        "fixture_id": manifest["fixture_id"],
        "fixture_source_commit": manifest["source_commit"],
        "scenario": scenario,
        "tier": tier,
        "arm": arm,
        "k": k,
        "n": n,
        "repeat": repeat,
        "order": order_label,
        "stop_policy": stop_policy,
        "base_url": base_url,
        "model": model,
        "kv_settings": manifest["kv_settings"],
        "engine_target": manifest["engine_target"],
        "sampling": sampling,
        "warmup_cached_tokens": warmup_cached,
        "total_duration_ms": round((trial_end_ns - t0_final) / 1e6, 4),
        "step_count": 0,
        "audit_logits": False,
        "note": "QEngine 2.7.1 qfn may ignore ignore_eos; check actual output_tokens.",
        "metadata": metadata or {},
    }
    return {"run": run_header, "steps": [], "requests": ordered}


def write_trial_jsonl(trial: dict[str, Any], path: Path, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with path.open(mode, encoding="utf-8") as f:
        f.write(json.dumps(trial["run"], separators=(",", ":")) + "\n")
        for r in trial["requests"]:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--tokenizer-dir", type=Path, default=ROOT / "build/tokenizer")
    p.add_argument("--base-url", default="http://127.0.0.1:18472/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--scenario", choices=BROKER_SCENARIOS, required=True)
    p.add_argument("--tier", choices=("short", "long", "prefix"), required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--k", type=int, choices=(0, 1, 2), required=True)
    p.add_argument("--n", type=int, choices=(1, 2, 4, 8), required=True)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--order", choices=("forward", "reversed"), default="forward")
    p.add_argument(
        "--stop-policy",
        choices=("ignore_eos_to_max_tokens", "eos_or_max_tokens"),
        default="eos_or_max_tokens",
    )
    p.add_argument("--context-window", type=int, default=24576)
    p.add_argument("--timeout", type=float, default=240.0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--append", action="store_true")
    args = p.parse_args()

    manifest, _ = load_fixture(args.fixture)
    if args.scenario == "prefix_reuse" and args.tier != "prefix":
        raise SystemExit("prefix_reuse requires --tier prefix")
    if args.scenario != "prefix_reuse" and args.tier == "prefix":
        raise SystemExit("--tier prefix requires --scenario prefix_reuse")

    reqs = manifest["scenarios"][args.scenario][args.tier][str(args.n)]["requests"]
    messages_by_task = {
        r["task_id"]: reconstruct_messages(manifest, args.tier, r["task_id"], args.tokenizer_dir)
        for r in reqs
    }
    trial = run_broker_trial(
        manifest,
        messages_by_task,
        base_url=args.base_url,
        model=args.model,
        scenario=args.scenario,
        tier=args.tier,
        arm=args.arm,
        k=args.k,
        n=args.n,
        repeat=args.repeat,
        order_label=args.order,
        stop_policy=args.stop_policy,
        timeout_s=args.timeout,
        context_window=args.context_window,
    )
    write_trial_jsonl(trial, args.output, append=args.append)
    print(f"wrote {args.output} ({len(trial['requests'])} requests)")


if __name__ == "__main__":
    main()
