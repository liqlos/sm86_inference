"""Offline P1 runtime shape-dispatch prototype and CUDA Graph key contract.

Models per-operation kernel selection across QEngine 2.7.1 step_rows.cuh shapes
without modifying any CUDA kernels. Unknown or unmeasured shapes strictly fall
back to "stock". Graph keys include the exact selected per-operation tuple so
changing any kernel for a given (nseg, m, k) can never replay a stale graph.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from typing import Any

OPS = (
    "trunk_b",
    "gdn_conv",
    "gdn_rec",
    "qsa_attn",
    "moe_router",
    "moe_down",
    "hc_rw",
)


@dataclass(frozen=True)
class ShapeDescriptor:
    m: int
    nseg: int
    k: int
    ragged: bool = False
    ngpu: int = 1
    stage_first: bool = True
    stage_last: bool = True
    state16_mode: int = 1
    abn: int = 1
    dec_split: int = 8
    has_shared_expert: bool = True
    lpb: bool = False
    bmask: bool = False
    con: bool = False
    bsamp: bool = False
    free_vram_mb: int = 4096
    scratch_bytes_avail: int = 1024 * 1024 * 16
    arm_id: int = 1

    def validate(self) -> None:
        if self.m < 1 or self.nseg < 1:
            raise ValueError(f"invalid shape m={self.m}, nseg={self.nseg}")
        if self.m < self.nseg:
            raise ValueError(f"total rows m={self.m} cannot be less than nseg={self.nseg}")
        if self.k < 0:
            raise ValueError(f"invalid draft depth k={self.k}")

    @property
    def dependent_rows(self) -> bool:
        """True when at least one segment verifies multiple dependent rows (MTP/lookup)."""
        return self.m > self.nseg


@dataclass(frozen=True)
class OpCandidate:
    op: str
    impl: str
    min_m: int
    max_m: int
    require_independent_rows: bool = False
    require_single_gpu: bool = True
    require_state16_mode: int | None = 1
    require_abn: int | None = None
    require_dec_split: int | None = None
    require_shared_expert: bool = False
    min_free_vram_mb: int = 0
    bytes_per_row: int = 0
    verified: bool = False
    evidence: str = "unmeasured"


@dataclass(frozen=True)
class BatchGraphKey:
    """Collision-free CUDA Graph key extending step_rows.cuh:1173.

    Includes both QEngine's existing state flags and the exact selected
    per-operation implementation tuple so dynamic switching cannot reuse a
    graph captured with a different kernel.
    """

    arm_id: int
    lpb: bool
    bmask: bool
    con: bool
    ragged_m: int
    nseg: int
    k: int
    bsamp: bool
    state16_mode: int
    ngpu: int
    selected_ops: tuple[tuple[str, str], ...]


def stock_key_bits(shape: ShapeDescriptor) -> int:
    """Reproduce QEngine 2.7.1 step_rows.cuh:1173 bit-packed key for audit checks."""
    return (
        (shape.arm_id << 45)
        | (int(shape.lpb) << 43)
        | (int(shape.bmask) << 42)
        | (int(shape.con) << 40)
        | ((shape.m if shape.ragged else 0) << 24)
        | (shape.nseg << 16)
        | (shape.k << 1)
        | int(shape.bsamp)
    )


def default_verified_table() -> list[OpCandidate]:
    """Current verified baseline rules derived strictly from qfn271.patch & mtp271.patch.

    Shapes beyond m=8 (e.g. m=12, 16, 24) are intentionally omitted until P0
    histograms rank them and P1 verifies accuracy and performance.
    """
    return [
        OpCandidate(
            op="trunk_b",
            impl="sm86_fast_trunk",
            min_m=1,
            max_m=8,
            require_independent_rows=False,
            verified=True,
            evidence="mtp271.patch trunk_b (full profile at m<=8, single GPU, S16=1)",
        ),
        OpCandidate(
            op="gdn_conv",
            impl="sm86_conv_rec7",
            min_m=1,
            max_m=8,
            require_independent_rows=True,
            verified=True,
            evidence="mtp271.patch gdn_b (single-row kernels at m == nseg)",
        ),
        OpCandidate(
            op="gdn_rec",
            impl="sm86_rec_fast",
            min_m=1,
            max_m=8,
            require_independent_rows=True,
            require_abn=1,
            verified=True,
            evidence="mtp271.patch gdn_b (single-row kernels at m == nseg, S16=1, abn=1)",
        ),
        OpCandidate(
            op="qsa_attn",
            impl="sm86_qsa_cohort",
            min_m=1,
            max_m=1,
            require_independent_rows=True,
            require_dec_split=8,
            verified=True,
            evidence="qfn271.patch:1024 (requires m == 1, dec_split == 8)",
        ),
        OpCandidate(
            op="qsa_attn",
            impl="sm86_qsa_fast",
            min_m=1,
            max_m=8,
            require_independent_rows=False,
            verified=True,
            evidence="qfn271.patch:1034 (bounded to current trunk_b m<=8)",
        ),
        OpCandidate(
            op="moe_router",
            impl="sm86_route_v5",
            min_m=1,
            max_m=8,
            require_independent_rows=False,
            verified=True,
            evidence="qfn271.patch:682 (m<=8)",
        ),
        OpCandidate(
            op="moe_down",
            impl="sm86_down",
            min_m=1,
            max_m=8,
            require_independent_rows=False,
            require_shared_expert=True,
            bytes_per_row=65536,
            verified=True,
            evidence="qfn271.patch:751 (requires L.shr && m<=8)",
        ),
        OpCandidate(
            op="hc_rw",
            impl="sm86_hc_l2u",
            min_m=1,
            max_m=8,
            require_independent_rows=False,
            verified=True,
            evidence="qfn271.patch:382 (m<=8)",
        ),
    ]


def pending_candidates() -> list[OpCandidate]:
    """Keep direct-engine candidates pending until matching server-path validation."""
    evidence = "Qwen4 KF4 DenseINT8 TP1 direct replay: docs/P1-DISPATCH.md"
    return [
        OpCandidate(op="gdn_conv", impl="sm86_conv_rows", min_m=2, max_m=16, evidence=evidence),
        OpCandidate(
            op="gdn_rec", impl="sm86_rec_rows", min_m=2, max_m=16, require_abn=1, evidence=evidence
        ),
        OpCandidate(op="qsa_attn", impl="sm86_k_qsa_pipe", min_m=9, max_m=16, evidence=evidence),
        OpCandidate(
            op="moe_gate", impl="sm86_gate_rows", min_m=9, max_m=16, require_shared_expert=True, evidence=evidence
        ),
        OpCandidate(
            op="moe_down", impl="sm86_down_rows", min_m=9, max_m=16, require_shared_expert=True, evidence=evidence
        ),
    ]



def is_eligible(cand: OpCandidate, shape: ShapeDescriptor) -> bool:
    if not cand.verified:
        return False
    if not (cand.min_m <= shape.m <= cand.max_m):
        return False
    if cand.require_independent_rows and shape.dependent_rows:
        return False
    if cand.require_single_gpu and not (shape.ngpu == 1 and shape.stage_first and shape.stage_last):
        return False
    if cand.require_state16_mode is not None and shape.state16_mode != cand.require_state16_mode:
        return False
    if cand.require_abn is not None and shape.abn != cand.require_abn:
        return False
    if cand.require_dec_split is not None and shape.dec_split != cand.require_dec_split:
        return False
    if cand.require_shared_expert and not shape.has_shared_expert:
        return False
    if shape.free_vram_mb < cand.min_free_vram_mb:
        return False
    if cand.bytes_per_row * shape.m > shape.scratch_bytes_avail:
        return False
    return True


class DispatchTable:
    """Selects verified per-operation kernels with strict stock fallback."""

    def __init__(self, candidates: list[OpCandidate] | None = None) -> None:
        self.candidates = list(candidates if candidates is not None else default_verified_table())

    def select(self, shape: ShapeDescriptor) -> tuple[dict[str, str], BatchGraphKey]:
        shape.validate()
        selected: dict[str, str] = {}
        for op in OPS:
            chosen = "stock"
            if shape.arm_id != 0:
                for cand in self.candidates:
                    if cand.op == op and is_eligible(cand, shape):
                        chosen = cand.impl
                        break
            selected[op] = chosen
        key = BatchGraphKey(
            arm_id=shape.arm_id,
            lpb=shape.lpb,
            bmask=shape.bmask,
            con=shape.con,
            ragged_m=shape.m if shape.ragged else 0,
            nseg=shape.nseg,
            k=shape.k,
            bsamp=shape.bsamp,
            state16_mode=shape.state16_mode,
            ngpu=shape.ngpu,
            selected_ops=tuple((op, selected[op]) for op in OPS),
        )
        return selected, key


class GraphCache:
    """Simulates CUDA Graph capture/reuse keyed strictly by BatchGraphKey."""

    def __init__(self, table: DispatchTable) -> None:
        self.table = table
        self.graphs: dict[BatchGraphKey, dict[str, str]] = {}
        self.captures = 0
        self.hits = 0

    def run(self, shape: ShapeDescriptor) -> dict[str, Any]:
        selected, key = self.table.select(shape)
        if key in self.graphs:
            # Invariant: a cache hit must match the exact selected op tuple.
            assert self.graphs[key] == selected, "graph key collision detected"
            self.hits += 1
            action = "hit"
        else:
            self.graphs[key] = dict(selected)
            self.captures += 1
            action = "capture"
        return {
            "m": shape.m,
            "nseg": shape.nseg,
            "k": shape.k,
            "action": action,
            "selected": selected,
            "stock_key_hex": hex(stock_key_bits(shape)),
        }


def simulate_ramp(k: int, arm_id: int = 1) -> dict[str, Any]:
    """Walk dynamic session transitions 1 -> 2 -> 4 -> 8 -> 1 for draft depth k."""
    seq = [1, 2, 4, 8, 4, 2, 1, 1, 2, 4, 8, 1]
    cache = GraphCache(DispatchTable())
    events = []
    for nseg in seq:
        shape = ShapeDescriptor(m=nseg * (k + 1), nseg=nseg, k=k, arm_id=arm_id)
        events.append(cache.run(shape))
    return {
        "k": k,
        "unique_graphs": len(cache.graphs),
        "captures": cache.captures,
        "hits": cache.hits,
        "events": events,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("simulate", help="Simulate 1 -> 2 -> 4 -> 8 -> 1 transitions")
    ps.add_argument("--k", type=int, choices=(0, 1, 2), default=1)
    ps.add_argument("--json", action="store_true")
    pt = sub.add_parser("table", help="Print verified baseline dispatch rules")
    pt.add_argument("--json", action="store_true")
    args = p.parse_args()

    if args.cmd == "table":
        rows = [asdict(c) for c in default_verified_table()]
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                print(
                    f"{r['op']:10s} {r['impl']:16s} m=[{r['min_m']},{r['max_m']}] "
                    f"indep={r['require_independent_rows']} ev={r['evidence']}"
                )
    elif args.cmd == "simulate":
        res = simulate_ramp(args.k)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"K={res['k']}: unique_graphs={res['unique_graphs']} "
                f"captures={res['captures']} hits={res['hits']}"
            )
            for ev in res["events"]:
                print(
                    f"  nseg={ev['nseg']} m={ev['m']:2d} [{ev['action']:7s}] "
                    f"trunk={ev['selected']['trunk_b']} rec={ev['selected']['gdn_rec']} "
                    f"qsa={ev['selected']['qsa_attn']} moe={ev['selected']['moe_down']}"
                )


if __name__ == "__main__":
    main()
