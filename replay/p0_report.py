"""Analyze unified sm86.p0_run.v1 JSONL telemetry (standard library only).

Validates required telemetry fields, joins strictly by explicit request_id
(never by prompt/output lengths), separates prefill wait from decode execution,
ranks active-segment / verification-row shapes, summarizes cross-repeat spread,
and checks output/cache/draft/logit equivalence across arms.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "replay") not in sys.path:
    sys.path.insert(0, str(ROOT / "replay"))

from p0_fixture import DEFAULT_MANIFEST  # noqa: E402


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def load_trials(paths: list[Path], required_fields: list[str] | None = None) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    for path in paths:
        current: dict[str, Any] | None = None
        seen_ids: set[str] = set()
        for lineno, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            rtype = rec.get("type")
            if rtype == "run":
                if rec.get("schema") != "sm86.p0_run.v1":
                    raise ValueError(f"{path}:{lineno}: unexpected schema {rec.get('schema')}")
                current = {"path": str(path), "run": rec, "prefills": [], "steps": [], "requests": []}
                trials.append(current)
                seen_ids = set()
            elif rtype == "prefill":
                if current is None:
                    raise ValueError(f"{path}:{lineno}: prefill record before run header")
                current["prefills"].append(rec)
            elif rtype == "step":
                if current is None:
                    raise ValueError(f"{path}:{lineno}: step record before run header")
                current["steps"].append(rec)
            elif rtype == "request":
                if current is None:
                    raise ValueError(f"{path}:{lineno}: request record before run header")
                req_id = rec.get("request_id")
                if not req_id:
                    raise ValueError(f"{path}:{lineno}: missing request_id")
                if req_id in seen_ids:
                    raise ValueError(f"{path}:{lineno}: duplicate request_id {req_id}")
                seen_ids.add(req_id)
                if required_fields:
                    missing = [f for f in required_fields if f not in rec]
                    if missing:
                        raise ValueError(f"{path}:{lineno}: missing telemetry fields {missing}")
                current["requests"].append(rec)
            else:
                raise ValueError(f"{path}:{lineno}: unknown record type {rtype}")
    return trials


def summarize_trial(trial: dict[str, Any]) -> dict[str, Any]:
    run = trial["run"]
    reqs = trial["requests"]
    steps = trial["steps"]
    if not reqs:
        raise ValueError(f"{trial['path']}: trial has no request records")

    ttfts = [float(r["ttft_ms"]) for r in reqs]
    e2es = [float(r["e2e_ms"]) for r in reqs]
    all_itl = [float(x) for r in reqs for x in r["itl_ms"]]
    total_out = sum(int(r["output_tokens"]) for r in reqs)

    per_session_tps = []
    for r in reqs:
        gen_ms = max(0.0, float(r["e2e_ms"]) - float(r["ttft_ms"]))
        gen_toks = max(0, int(r["output_tokens"]) - 1)
        per_session_tps.append((gen_toks / (gen_ms / 1000.0)) if gen_ms > 0 else 0.0)

    # Aggregate throughput over trial total duration and pure decode time.
    total_dur_s = float(run["total_duration_ms"]) / 1000.0
    agg_wall_tps = (total_out / total_dur_s) if total_dur_s > 0 else 0.0

    # Direct runs supply per-step execution times; separate them from prefill waits.
    step_ms_sum = sum(float(s["step_ms"]) for s in steps)
    step_tok_sum = sum(int(s["tokens_out"]) for s in steps)
    prefill_wait_vals = [
        float(r["prefill_wait_ms"]) for r in reqs if r["prefill_wait_ms"] is not None
    ]
    total_prefill_wait_ms = sum(prefill_wait_vals) if prefill_wait_vals else None
    max_prefill_wait_ms = max(prefill_wait_vals) if prefill_wait_vals else None

    if steps:
        decode_only_tps = (step_tok_sum / (step_ms_sum / 1000.0)) if step_ms_sum > 0 else 0.0
        decode_start_ms = float(run.get("decode_start_ms", 0.0))
        gen_wall_ms = max(0.0, float(run["total_duration_ms"]) - decode_start_ms)
        # Same numerator (step_tok_sum) as decode_only_tps so difference reflects
        # mid-decode prefill stalls and host overhead cleanly.
        agg_gen_tps = (step_tok_sum / (gen_wall_ms / 1000.0)) if gen_wall_ms > 0 else 0.0
        non_step_ms = max(0.0, gen_wall_ms - step_ms_sum)
        non_step_pct = (non_step_ms / gen_wall_ms * 100.0) if gen_wall_ms > 0 else 0.0
    else:
        decode_only_tps = None
        non_step_ms = None
        non_step_pct = None
        firsts = [float(r["first_offset_ms"]) for r in reqs if "first_offset_ms" in r]
        lasts = [float(r["last_offset_ms"]) for r in reqs if "last_offset_ms" in r]
        if firsts and lasts and max(lasts) > min(firsts):
            gen_span_s = (max(lasts) - min(firsts)) / 1000.0
            agg_gen_tps = (total_out - len(reqs)) / gen_span_s
        else:
            agg_gen_tps = agg_wall_tps

    mid_decode_prefill_ms = sum(
        float(p["prefill_ms"]) for p in trial.get("prefills", []) if p.get("interrupted_slots", 0) > 0
    )

    # Rank (active_segments, verify_rows) shapes by total step time.
    shape_totals: dict[str, dict[str, Any]] = {}
    for s in steps:
        key = f"nsg={s['active_segments']},m={s['verify_rows']}"
        bucket = shape_totals.setdefault(
            key, {"steps": 0, "total_ms": 0.0, "tokens": 0, "path": s["selected_path"]}
        )
        bucket["steps"] += 1
        bucket["total_ms"] += float(s["step_ms"])
        bucket["tokens"] += int(s["tokens_out"])
    shapes_ranked = [
        {
            "shape": k,
            "steps": v["steps"],
            "total_ms": round(v["total_ms"], 3),
            "mean_ms": round(v["total_ms"] / v["steps"], 4),
            "share_pct": round((v["total_ms"] / step_ms_sum * 100.0) if step_ms_sum else 0.0, 2),
            "tokens": v["tokens"],
            "path": v["path"],
        }
        for k, v in sorted(shape_totals.items(), key=lambda kv: kv[1]["total_ms"], reverse=True)
    ]

    cache_mismatches = [
        r["request_id"]
        for r in reqs
        if r.get("expected_cached_tokens") is not None
        and int(r["cached_tokens"]) != int(r["expected_cached_tokens"])
    ]
    accepted = sum(int(r["accepted_drafts"]) for r in reqs if r["accepted_drafts"] is not None)
    proposed = sum(int(r["proposed_drafts"]) for r in reqs if r["proposed_drafts"] is not None)

    return {
        "group_key": (
            run["source"],
            run["scenario"],
            run["tier"],
            run["arm"],
            int(run["k"]),
            int(run["n"]),
            run["stop_policy"],
        ),
        "run": run,
        "output_tokens": total_out,
        "agg_gen_tps": round(agg_gen_tps, 3),
        "agg_wall_tps": round(agg_wall_tps, 3),
        "decode_only_tps": round(decode_only_tps, 3) if decode_only_tps is not None else None,
        "per_session_tps": [round(x, 2) for x in per_session_tps],
        "ttft_ms": {
            "min": round(min(ttfts), 3),
            "p50": round(percentile(ttfts, 50) or 0.0, 3),
            "max": round(max(ttfts), 3),
        },
        "itl_ms": {
            "p50": round(percentile(all_itl, 50) or 0.0, 3) if all_itl else None,
            "p95": round(percentile(all_itl, 95) or 0.0, 3) if all_itl else None,
            "p99": round(percentile(all_itl, 99) or 0.0, 3) if all_itl else None,
        },
        "e2e_ms": {
            "min": round(min(e2es), 3),
            "max": round(max(e2es), 3),
            "total_duration_ms": round(float(run["total_duration_ms"]), 3),
        },
        "prefill_wait_ms": {
            "total": round(total_prefill_wait_ms, 3) if total_prefill_wait_ms is not None else None,
            "max_per_session": round(max_prefill_wait_ms, 3) if max_prefill_wait_ms is not None else None,
            "mid_decode_prefill_ms": round(mid_decode_prefill_ms, 3) if trial.get("prefills") else None,
            "step_ms_sum": round(step_ms_sum, 3) if steps else None,
            "non_step_ms": round(non_step_ms, 3) if non_step_ms is not None else None,
            "non_step_pct": round(non_step_pct, 2) if non_step_pct is not None else None,
        },
        "mtp": {
            "accepted": accepted if proposed else None,
            "proposed": proposed if proposed else None,
            "rate_pct": round(accepted / proposed * 100.0, 2) if proposed else None,
        },
        "cache_mismatches": cache_mismatches,
        "shapes": shapes_ranked,
        "by_task": {
            r["task_id"]: {
                "output_sha256": r["output_sha256"],
                "output_tokens": int(r["output_tokens"]),
                "cached_tokens": int(r["cached_tokens"]),
                "accepted_drafts": r["accepted_drafts"],
                "logit_row_sha256": r["logit_row_sha256"],
            }
            for r in reqs
        },
    }


def mean_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 3) if present else None


def change_pct(base: float | None, cand: float | None) -> float | None:
    return round((cand - base) / base * 100.0, 2) if base and cand is not None else None


def summarize_repeats(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for s in summaries:
        grouped[s["group_key"]].append(s)

    out = []
    for key, items in sorted(grouped.items()):
        tps_vals = [x["agg_gen_tps"] for x in items]
        mean_tps = sum(tps_vals) / len(tps_vals)
        spread_ms = max(x["e2e_ms"]["total_duration_ms"] for x in items) - min(
            x["e2e_ms"]["total_duration_ms"] for x in items
        )
        spread_pct = ((max(tps_vals) - min(tps_vals)) / mean_tps * 100.0) if mean_tps > 0 else 0.0
        ref_tasks = items[0]["by_task"]
        eq_mismatches = []
        for idx, it in enumerate(items[1:], 1):
            if it["by_task"] != ref_tasks:
                eq_mismatches.append(f"repeat {idx} differs from repeat 0")
        out.append(
            {
                "source": key[0],
                "scenario": key[1],
                "tier": key[2],
                "arm": key[3],
                "k": key[4],
                "n": key[5],
                "stop_policy": key[6],
                "repeats": len(items),
                "orders": [x["run"]["order"] for x in items],
                "agg_gen_tps_mean": round(mean_tps, 3),
                "agg_gen_tps_min": round(min(tps_vals), 3),
                "agg_gen_tps_max": round(max(tps_vals), 3),
                "agg_gen_tps_spread_pct": round(spread_pct, 2),
                "ttft_max_ms_mean": mean_or_none([x["ttft_ms"]["max"] for x in items]),
                "itl_p95_ms_mean": mean_or_none([x["itl_ms"]["p95"] for x in items]),
                "duration_spread_ms": round(spread_ms, 3),
                "equivalent_across_repeats": not eq_mismatches,
                "mismatches": eq_mismatches,
                "cache_mismatches": [m for x in items for m in x["cache_mismatches"]],
            }
        )
    return out


def compare_arms(
    repeat_groups: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    baseline_arm: str,
    candidate_arm: str,
) -> list[dict[str, Any]]:
    by_cell: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    tasks_by_cell: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    for g in repeat_groups:
        cell = (g["source"], g["scenario"], g["tier"], g["k"], g["n"], g["stop_policy"])
        by_cell[cell][g["arm"]] = g
    for s in summaries:
        k = s["group_key"]
        cell = (k[0], k[1], k[2], k[4], k[5], k[6])
        tasks_by_cell[cell].setdefault(k[3], s["by_task"])

    comparisons = []
    for cell, arms in sorted(by_cell.items()):
        if baseline_arm not in arms or candidate_arm not in arms:
            continue
        base = arms[baseline_arm]
        cand = arms[candidate_arm]
        gain_pct = (
            (cand["agg_gen_tps_mean"] - base["agg_gen_tps_mean"])
            / base["agg_gen_tps_mean"]
            * 100.0
            if base["agg_gen_tps_mean"] > 0
            else 0.0
        )
        max_spread = max(base["agg_gen_tps_spread_pct"], cand["agg_gen_tps_spread_pct"])
        base_tasks = tasks_by_cell[cell][baseline_arm]
        cand_tasks = tasks_by_cell[cell][candidate_arm]
        eq = (
            base["equivalent_across_repeats"]
            and cand["equivalent_across_repeats"]
            and base_tasks == cand_tasks
        )
        logits_verified = bool(base_tasks) and all(
            v.get("logit_row_sha256") is not None for v in base_tasks.values()
        ) and all(
            v.get("logit_row_sha256") is not None for v in cand_tasks.values()
        )
        repeated = min(base["repeats"], cand["repeats"]) >= 2
        exceeds = abs(gain_pct) > max_spread if repeated else None
        if not eq:
            verdict = "outputs_differ"
        elif not repeated:
            verdict = "needs_repeats"
        elif not exceeds:
            verdict = "within_variation"
        else:
            verdict = "faster" if gain_pct > 0 else "slower"
        comparisons.append(
            {
                "cell": {
                    "source": cell[0],
                    "scenario": cell[1],
                    "tier": cell[2],
                    "k": cell[3],
                    "n": cell[4],
                    "stop_policy": cell[5],
                },
                "baseline_tps": base["agg_gen_tps_mean"],
                "candidate_tps": cand["agg_gen_tps_mean"],
                "gain_pct": round(gain_pct, 2),
                "max_repeat_spread_pct": max_spread,
                "exceeds_variation": exceeds,
                "verdict": verdict,
                "ttft_max_change_pct": change_pct(base["ttft_max_ms_mean"], cand["ttft_max_ms_mean"]),
                "itl_p95_change_pct": change_pct(base["itl_p95_ms_mean"], cand["itl_p95_ms_mean"]),
                "equivalent": eq,
                "logits_verified": logits_verified,
            }
        )
    return comparisons


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--fixture", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--compare", nargs=2, metavar=("BASE_ARM", "CAND_ARM"))
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    manifest = json.loads(args.fixture.read_text("utf-8"))
    required = manifest["telemetry_fields"]
    trials = load_trials(args.files, required_fields=required)
    summaries = [summarize_trial(t) for t in trials]
    groups = summarize_repeats(summaries)
    comps = (
        compare_arms(groups, summaries, args.compare[0], args.compare[1])
        if args.compare
        else []
    )

    if args.json:
        print(
            json.dumps(
                {"trials": summaries, "groups": groups, "comparisons": comps},
                indent=2,
            )
        )
        return

    for s in summaries:
        r = s["run"]
        print(
            f"{r['source']:6s} {r['scenario']:12s} {r['tier']:6s} {r['arm']:17s} "
            f"K={r['k']} n={r['n']} r={r['repeat']} ({r['order']:8s}) "
            f"gen={s['agg_gen_tps']:6.1f} wall={s['agg_wall_tps']:6.1f} "
            f"dec_only={s['decode_only_tps'] if s['decode_only_tps'] is not None else '-':>6} "
            f"ttft_p50={s['ttft_ms']['p50']:6.1f}ms "
            f"itl_p95={s['itl_ms']['p95'] if s['itl_ms']['p95'] is not None else '-':>6} "
            f"pf_wait={s['prefill_wait_ms']['total'] if s['prefill_wait_ms']['total'] is not None else '-':>6}"
        )
        if s["shapes"]:
            top = ", ".join(f"{x['shape']}({x['share_pct']}%)" for x in s["shapes"][:3])
            print(f"  shapes: {top}")
        if s["cache_mismatches"]:
            print(f"  CACHE_MISMATCH: {s['cache_mismatches']}")

    if groups:
        print("\nGroups:")
        for g in groups:
            print(
                f"  {g['source']} {g['scenario']} {g['tier']} {g['arm']} K={g['k']} n={g['n']} "
                f"repeats={g['repeats']} mean={g['agg_gen_tps_mean']:.1f} "
                f"range=[{g['agg_gen_tps_min']:.1f},{g['agg_gen_tps_max']:.1f}] "
                f"spread={g['agg_gen_tps_spread_pct']:.2f}% eq={g['equivalent_across_repeats']}"
            )

    if comps:
        print("\nComparisons:")
        for c in comps:
            cell = c["cell"]
            print(
                f"  {cell['scenario']} {cell['tier']} K={cell['k']} n={cell['n']}: "
                f"{c['baseline_tps']:.1f} -> {c['candidate_tps']:.1f} ({c['gain_pct']:+.2f}%) "
                f"spread={c['max_repeat_spread_pct']:.2f}% "
                f"verdict={c['verdict']} ttft_max={c['ttft_max_change_pct']}% "
                f"itl_p95={c['itl_p95_change_pct']}% eq={c['equivalent']} "
                f"logits={c['logits_verified']}"
            )


if __name__ == "__main__":
    main()
