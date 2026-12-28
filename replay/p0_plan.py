"""Generate a balanced forward/reversed P0 sweep plan (dry-run by default).

Prints the exact commands for direct-engine or broker P0 runs using the frozen
p0-coding-v1 fixture, ordering repeats in ABBA (forward/reversed) pairs to
control for thermal, cache, and host-background drift.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "replay") not in sys.path:
    sys.path.insert(0, str(ROOT / "replay"))

from p0_fixture import DEFAULT_MANIFEST, load_fixture  # noqa: E402


def build_plan(
    *,
    mode: str,
    tiers: list[str],
    scenarios: list[str],
    ks: list[int],
    ns: list[int],
    arms: list[str],
    repeats: int,
    out_dir: Path,
    sm86_arm: str,
    base_url: str,
    model: str,
    stop_policy: str,
    audit_logits: bool,
    native_lib: str = "",
    fast_lib: str = "",
    fast_env: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    plan: list[dict[str, Any]] = []
    for scenario in scenarios:
        for tier in tiers:
            if (scenario == "prefix_reuse") != (tier == "prefix"):
                continue
            for n in ns:
                for k in ks:
                    valid_arms = [a for a in arms if not (a == "native_step" and n != 1)]
                    if not valid_arms:
                        continue
                    for rep in range(repeats):
                        # Alternate forward / reversed ordering across repeats (ABBA).
                        is_rev = rep % 2 == 1
                        seq = list(reversed(valid_arms)) if is_rev else valid_arms
                        order_label = "reversed" if is_rev else "forward"
                        for arm in seq:
                            out_path = out_dir / f"{mode}-{scenario}-{tier}-k{k}-n{n}.jsonl"
                            if mode == "direct":
                                cmd = [
                                    "python3",
                                    "replay/p0_direct.py",
                                    "--scenario",
                                    scenario,
                                    "--tier",
                                    tier,
                                    "--arm",
                                    arm,
                                    "--k",
                                    str(k),
                                    "--n",
                                    str(n),
                                    "--repeat",
                                    str(rep),
                                    "--order",
                                    order_label,
                                    "--stop-policy",
                                    stop_policy,
                                    "--output",
                                    str(out_path),
                                    "--append",
                                ]
                                if arm == "fast_step_batch" and sm86_arm:
                                    cmd.extend(["--sm86-arm", sm86_arm])
                                if audit_logits and n == 1 and k == 0:
                                    cmd.append("--audit-logits")
                                env_prefix: list[str] = []
                                if arm == "fast_step_batch":
                                    if fast_lib:
                                        env_prefix.append(f"QE_LIB={fast_lib}")
                                    if fast_env:
                                        env_prefix.extend(f"{ek}={ev}" for ek, ev in fast_env.items())
                                elif native_lib:
                                    env_prefix.append(f"QE_LIB={native_lib}")
                                if env_prefix:
                                    cmd = ["env", *env_prefix, *cmd]
                            else:
                                cmd = [
                                    "python3",
                                    "opencode/p0_broker.py",
                                    "--base-url",
                                    base_url,
                                    "--model",
                                    model,
                                    "--scenario",
                                    scenario,
                                    "--tier",
                                    tier,
                                    "--arm",
                                    arm,
                                    "--k",
                                    str(k),
                                    "--n",
                                    str(n),
                                    "--repeat",
                                    str(rep),
                                    "--order",
                                    order_label,
                                    "--stop-policy",
                                    stop_policy,
                                    "--output",
                                    str(out_path),
                                    "--append",
                                ]
                            plan.append(
                                {
                                    "mode": mode,
                                    "scenario": scenario,
                                    "tier": tier,
                                    "arm": arm,
                                    "k": k,
                                    "n": n,
                                    "repeat": rep,
                                    "order": order_label,
                                    "output": str(out_path),
                                    "cmd": cmd,
                                }
                            )
    return plan


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--mode", choices=("direct", "broker"), required=True)
    p.add_argument("--tiers", nargs="+", default=["short", "long", "prefix"])
    p.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Defaults to decode_sync staggered prefix_reuse (direct) or simultaneous staggered prefix_reuse (broker)",
    )
    p.add_argument("--k", dest="ks", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n", dest="ns", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument(
        "--arms",
        nargs="+",
        default=["native_step", "native_step_batch", "fast_step_batch"],
    )
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--out-dir", type=Path, default=Path("build/p0-runs"))
    p.add_argument("--sm86-arm", default="")
    p.add_argument("--base-url", default="http://127.0.0.1:18472/v1")
    p.add_argument("--model", default="local")
    p.add_argument(
        "--stop-policy",
        choices=("ignore_eos_to_max_tokens", "eos_or_max_tokens"),
        default="eos_or_max_tokens",
    )
    p.add_argument("--audit-logits", action="store_true", help="Separate correctness pass only (slows timings)")
    p.add_argument("--native-lib", default="", help="Path to native libqflash_q35.so (prefixes QE_LIB=...)")
    p.add_argument("--fast-lib", default="", help="Path to fast libqflash_q35.so (prefixes QE_LIB=...)")
    p.add_argument("--with-fast-defaults", action="store_true", help="Attach QEngine 2.7.1 fast FLASH_* flags")
    args = p.parse_args()

    # Validate fixture exists and passes manifest load before emitting commands.
    manifest, _ = load_fixture(args.fixture)
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    if args.audit_logits and args.repeats > 1:
        print("# NOTE: --audit-logits slows decoding; keep timing runs separate without it.", file=sys.stderr)
    fast_env = (
        {
            "FLASH_SM86_PLAIN": "2",
            "FLASH_SM86_IDX_ROWS": "320",
            "FLASH_SM86_REUSE": "7",
            "FLASH_SM86_TOUCH": "6",
            "FLASH_SM86_WAVES": "1",
            "FLASH_SM86_W8": "7",
            "FLASH_PF_STAGE_MB": "4",
        }
        if args.with_fast_defaults
        else None
    )
    scenarios = args.scenarios or (
        ["decode_sync", "staggered", "prefix_reuse"]
        if args.mode == "direct"
        else ["simultaneous", "staggered", "prefix_reuse"]
    )
    plan = build_plan(
        mode=args.mode,
        tiers=args.tiers,
        scenarios=scenarios,
        ks=args.ks,
        ns=args.ns,
        arms=args.arms,
        repeats=args.repeats,
        out_dir=args.out_dir,
        sm86_arm=args.sm86_arm,
        base_url=args.base_url,
        model=args.model,
        stop_policy=args.stop_policy,
        audit_logits=args.audit_logits,
        native_lib=args.native_lib,
        fast_lib=args.fast_lib,
        fast_env=fast_env,
    )
    print(f"# P0 {args.mode} plan for {manifest['fixture_id']} ({len(plan)} runs, ABBA order)")
    for item in plan:
        print(shlex.join(item["cmd"]))


if __name__ == "__main__":
    main()
