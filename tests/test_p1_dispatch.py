"""Offline unit tests for P1 per-operation dispatch rules and graph-key isolation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replay"))

import p1_dispatch  # noqa: E402


class TestP1Dispatch(unittest.TestCase):
    def setUp(self) -> None:
        self.table = p1_dispatch.DispatchTable()

    def test_dependent_rows_never_select_single_row_recurrence(self) -> None:
        # 2 segments verifying K=1 => m=4, nseg=2 (dependent rows within each segment).
        shape = p1_dispatch.ShapeDescriptor(m=4, nseg=2, k=1)
        sel, _ = self.table.select(shape)
        self.assertEqual(sel["trunk_b"], "sm86_fast_trunk")
        self.assertEqual(sel["gdn_conv"], "stock")
        self.assertEqual(sel["gdn_rec"], "stock")
        self.assertEqual(sel["qsa_attn"], "sm86_qsa_fast")

        # 4 segments K=0 => m=4, nseg=4 (independent rows).
        indep = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0)
        sel_indep, _ = self.table.select(indep)
        self.assertEqual(sel_indep["gdn_conv"], "sm86_conv_rec7")
        self.assertEqual(sel_indep["gdn_rec"], "sm86_rec_fast")

    def test_single_row_cohort_and_multi_row_fallback(self) -> None:
        s1 = p1_dispatch.ShapeDescriptor(m=1, nseg=1, k=0, dec_split=8)
        self.assertEqual(self.table.select(s1)[0]["qsa_attn"], "sm86_qsa_cohort")

        s1_bad_split = p1_dispatch.ShapeDescriptor(m=1, nseg=1, k=0, dec_split=4)
        self.assertEqual(self.table.select(s1_bad_split)[0]["qsa_attn"], "sm86_qsa_fast")

    def test_unknown_shapes_and_guard_failures_fall_back_to_stock(self) -> None:
        # Beyond m=8 (e.g. 4 full K=2 => m=12, 8 full K=1 => m=16, 8 full K=2 => m=24).
        for m, nseg, k in [(12, 4, 2), (16, 8, 1), (24, 8, 2), (13, 5, 2)]:
            sel, _ = self.table.select(p1_dispatch.ShapeDescriptor(m=m, nseg=nseg, k=k))
            self.assertTrue(all(v == "stock" for v in sel.values()), (m, sel))

        # Multi-GPU / pipeline stage falls back to stock.
        multi_gpu = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0, ngpu=2)
        self.assertTrue(all(v == "stock" for v in self.table.select(multi_gpu)[0].values()))

        # Non-S16=1 state layout falls back to stock for gated ops.
        bad_s16 = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0, state16_mode=2)
        self.assertTrue(all(v == "stock" for v in self.table.select(bad_s16)[0].values()))

        # Missing shared expert disables sm86_down only.
        no_shr = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0, has_shared_expert=False)
        sel_no_shr, _ = self.table.select(no_shr)
        self.assertEqual(sel_no_shr["moe_down"], "stock")
        self.assertEqual(sel_no_shr["trunk_b"], "sm86_fast_trunk")

        # Insufficient scratch buffer disables sm86_down.
        tight_buf = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0, scratch_bytes_avail=1024)
        self.assertEqual(self.table.select(tight_buf)[0]["moe_down"], "stock")

        # arm_id=0 always forces stock.
        stock_arm = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0, arm_id=0)
        self.assertTrue(all(v == "stock" for v in self.table.select(stock_arm)[0].values()))

    def test_graph_key_distinguishes_kernel_selection_for_same_shape(self) -> None:
        shape = p1_dispatch.ShapeDescriptor(m=4, nseg=4, k=0, arm_id=1)
        t_a = p1_dispatch.DispatchTable(
            [
                p1_dispatch.OpCandidate(
                    op="moe_down", impl="sm86_down_v1", min_m=1, max_m=8, verified=True
                )
            ]
        )
        t_b = p1_dispatch.DispatchTable(
            [
                p1_dispatch.OpCandidate(
                    op="moe_down", impl="sm86_down_v2", min_m=1, max_m=8, verified=True
                )
            ]
        )
        # Stock bit-packed key collides because shape and arm_id are identical.
        self.assertEqual(p1_dispatch.stock_key_bits(shape), p1_dispatch.stock_key_bits(shape))
        # Collision-free BatchGraphKey separates the two captured graphs.
        _, key_a = t_a.select(shape)
        _, key_b = t_b.select(shape)
        self.assertNotEqual(key_a, key_b)

    def test_unverified_candidates_are_never_selected(self) -> None:
        t = p1_dispatch.DispatchTable(
            [
                p1_dispatch.OpCandidate(
                    op="trunk_b", impl="proto_m16", min_m=1, max_m=16, verified=False
                )
            ]
        )
        sel, _ = t.select(p1_dispatch.ShapeDescriptor(m=16, nseg=8, k=1))
        self.assertEqual(sel["trunk_b"], "stock")

    def test_pending_kernels_stay_off_until_verified(self) -> None:
        pending = p1_dispatch.pending_candidates()
        self.assertTrue(all(not c.verified for c in pending))
        combined = p1_dispatch.DispatchTable(p1_dispatch.default_verified_table() + pending)
        for m, nseg, k in [(4, 2, 1), (8, 4, 1), (12, 4, 2), (16, 8, 1)]:
            shape = p1_dispatch.ShapeDescriptor(m=m, nseg=nseg, k=k)
            self.assertEqual(combined.select(shape)[0], self.table.select(shape)[0])

    def test_dynamic_ramp_1_2_4_8_1_reuses_graphs_without_collision(self) -> None:
        for k in (0, 1, 2):
            res = p1_dispatch.simulate_ramp(k)
            # Sequence has 4 distinct session counts: 1, 2, 4, 8.
            self.assertEqual(res["unique_graphs"], 4)
            self.assertEqual(res["captures"], 4)
            self.assertEqual(res["hits"], 8)
            for ev in res["events"]:
                if ev["m"] > 8:
                    self.assertTrue(all(v == "stock" for v in ev["selected"].values()))
                else:
                    self.assertEqual(ev["selected"]["trunk_b"], "sm86_fast_trunk")

    def test_invalid_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.table.select(p1_dispatch.ShapeDescriptor(m=2, nseg=4, k=0))


if __name__ == "__main__":
    unittest.main()
