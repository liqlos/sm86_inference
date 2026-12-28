"""Offline unit tests for P0 fixture, direct/broker runners, planner, and report."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "replay"))
sys.path.insert(0, str(ROOT / "opencode"))

import p0_broker  # noqa: E402
import p0_direct  # noqa: E402
import p0_fixture  # noqa: E402
import p0_plan  # noqa: E402
import p0_report  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.ns = 0

    def __call__(self) -> int:
        return self.ns

    def advance_ms(self, ms: float) -> None:
        self.ns += int(ms * 1_000_000)


class MockEngine:
    """Deterministic in-memory mock implementing the QEngine 2.7.1 subset used by p0_direct."""

    def __init__(
        self,
        clock: FakeClock,
        *,
        prefill_ms: float = 100.0,
        step_ms: float = 10.0,
        shared_prefix_len: int = 0,
        k_accept: int = 0,
        token_bias: int = 0,
        has_ignore_eos: bool = False,
        vocab_size: int = 16,
    ) -> None:
        self.clock = clock
        self.prefill_ms = prefill_ms
        self.step_ms = step_ms
        self.shared_prefix_len = shared_prefix_len
        self.k_accept = k_accept
        self.token_bias = token_bias
        self.vocab_size = vocab_size
        self.fns = {"qe_resume", "qe_set_limit", "qe_reset"}
        if has_ignore_eos:
            self.fns.add("qe_set_ignore_eos")
        self.next_slot = 0
        self.slots: dict[int, dict] = {}
        self.cached_prefix: list[int] | None = None
        self.current_slot: int | None = None
        self.last_token = 0
        self.step_calls = 0
        self.step_batch_calls = 0
        self.h = object()
        self.lib = self._make_lib()

    def _make_lib(self):
        mock = self

        class FakeDebugLogits:
            argtypes = None
            restype = None

            def __call__(self, _h, buf):
                for i in range(mock.vocab_size):
                    buf[i] = float(mock.last_token + i)
                return mock.vocab_size

        class FakeDraftStats:
            argtypes = None
            restype = None

            def __call__(self, _h, slot, arr):
                st = mock.slots.get(slot, {"steps": 0, "drafted": 0, "accepted": 0})
                arr[0] = st.get("steps", 0)
                arr[1] = st.get("drafted", 0)
                arr[2] = st.get("accepted", 0)
                arr[3] = 0
                arr[4] = 0

        class FakeEcStats:
            argtypes = None
            restype = None

            def __call__(self, _h, arr):
                arr[0] = mock.step_batch_calls + mock.step_calls
                arr[1] = arr[0] * 4
                arr[2] = arr[0]
                arr[3] = arr[0]
                arr[4] = 38156
                arr[5] = 2804
                arr[6] = 2804
                arr[7] = 2804
                arr[8] = 10
                arr[9] = 2
                arr[10] = 3

        class FakeLastBatch:
            argtypes = None
            restype = None

            def __call__(self, _h, arr):
                nr, m_rows, kb = mock.last_batch_tuple
                arr[0] = nr
                arr[1] = m_rows
                arr[2] = kb
                arr[3] = 1
                arr[4] = 1 if (m_rows <= 8 and nr == m_rows) else (2 if m_rows <= 8 else 0)
                arr[5] = mock.step_batch_calls
                return 6

        class FakeLib:
            qe_debug_logits = FakeDebugLogits()
            qe_draft_stats = FakeDraftStats()
            qe_expert_cache_stats = FakeEcStats()
            qe_debug_last_batch = FakeLastBatch()

        self.last_batch_tuple = (0, 0, 0)
        return FakeLib()

    def vocab(self) -> int:
        return self.vocab_size

    def reset(self) -> None:
        self.slots.clear()
        self.cached_prefix = None
        self.next_slot = 0

    def set_sampling(self, *_args, **_kwargs) -> None:
        pass

    def set_no_lookup(self, _slot: int, _off: bool = True) -> None:
        pass

    def set_ignore_eos(self, _slot: int, _on: bool) -> None:
        pass

    def set_limit(self, slot: int, tokens: int) -> None:
        self.slots[slot]["remain"] = tokens

    def start(self, ids: list[int], k: int = 3, affinity: int = 0) -> tuple[int, int, int]:
        cached = 0
        if self.cached_prefix is not None and ids[: len(self.cached_prefix)] == self.cached_prefix:
            cached = len(self.cached_prefix)
        elif self.shared_prefix_len and len(ids) == self.shared_prefix_len:
            self.cached_prefix = list(ids)
        self.clock.advance_ms(self.prefill_ms if cached == 0 else self.prefill_ms / 10.0)
        slot = self.next_slot
        self.next_slot += 1
        first_tok = (100 + affinity + self.token_bias) % 10000
        self.slots[slot] = {
            "k": k,
            "count": 0,
            "remain": 10**6,
            "affinity": affinity,
            "steps": 0,
            "drafted": 0,
            "accepted": 0,
        }
        self.current_slot = slot
        self.last_token = first_tok
        return first_tok, cached, slot

    def resume(self, slot: int) -> None:
        self.current_slot = slot

    def _emit_for(self, slot: int) -> list[int]:
        st = self.slots[slot]
        drafts = self.k_accept if st["k"] > 0 else 0
        n_emit = min(1 + drafts, max(1, st["remain"]))
        st["steps"] += 1
        if st["k"] > 0:
            st["drafted"] += st["k"]
            st["accepted"] += n_emit - 1
        out = []
        for _ in range(n_emit):
            st["count"] += 1
            st["remain"] -= 1
            tok = (1000 + st["affinity"] * 10 + st["count"] + self.token_bias) % 10000
            out.append(tok)
        self.last_token = out[-1]
        return out

    def step(self) -> list[int]:
        self.step_calls += 1
        self.clock.advance_ms(self.step_ms)
        assert self.current_slot is not None
        return self._emit_for(self.current_slot)

    def step_batch(self, slots: list[int]) -> list[list[int]]:
        self.step_batch_calls += 1
        m_rows = sum(1 + self.slots[s]["k"] for s in slots)
        kb = max((self.slots[s]["k"] for s in slots), default=0)
        self.last_batch_tuple = (len(slots), m_rows, kb)
        self.clock.advance_ms(self.step_ms + len(slots))
        return [self._emit_for(s) for s in slots]

    def release(self, slot: int) -> None:
        self.slots.pop(slot, None)


class TestP0Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest, cls.tokens = p0_fixture.load_fixture()

    def test_fixture_manifest_and_prefix_exactness(self) -> None:
        pt = self.manifest["tiers"]["prefix"]
        plen = pt["shared_prefix_tokens"]
        ref = None
        for t in pt["tasks"]:
            ids = self.tokens["prefix"][t["id"]]
            self.assertEqual(len(ids), t["prompt_tokens"])
            if ref is None:
                ref = ids[:plen]
            else:
                self.assertEqual(ids[:plen], ref)

    def test_direct_decode_sync_and_logit_audit_guard(self) -> None:
        clock = FakeClock()
        eng = MockEngine(clock, prefill_ms=25.0, step_ms=5.0, k_accept=0)
        trial = p0_direct.run_trial(
            eng,
            self.manifest,
            self.tokens,
            scenario="decode_sync",
            tier="short",
            arm="native_step",
            k=0,
            n=1,
            repeat=0,
            order_label="forward",
            stop_policy="ignore_eos_to_max_tokens",
            stops={248046},
            audit_logits=True,
            clock_ns=clock,
        )
        self.assertEqual(eng.step_calls, 511)
        self.assertEqual(eng.step_batch_calls, 0)
        self.assertEqual(trial["run"]["effective_stop_policy"], "eos_or_max_tokens")
        self.assertIsNotNone(trial["requests"][0]["logit_row_sha256"])

        with self.assertRaises(ValueError):
            p0_direct.run_trial(
                eng,
                self.manifest,
                self.tokens,
                scenario="decode_sync",
                tier="short",
                arm="fast_step_batch",
                k=1,
                n=1,
                repeat=0,
                order_label="forward",
                stop_policy="ignore_eos_to_max_tokens",
                stops={248046},
                audit_logits=True,
                clock_ns=clock,
            )

    def test_direct_staggered_separates_prefill_wait_and_tracks_shapes(self) -> None:
        clock = FakeClock()
        eng = MockEngine(clock, prefill_ms=200.0, step_ms=20.0, k_accept=1)
        trial = p0_direct.run_trial(
            eng,
            self.manifest,
            self.tokens,
            scenario="staggered",
            tier="short",
            arm="fast_step_batch",
            k=1,
            n=4,
            repeat=0,
            order_label="forward",
            stop_policy="ignore_eos_to_max_tokens",
            stops={248046},
            clock_ns=clock,
        )
        self.assertEqual(len(trial["requests"]), 4)
        self.assertEqual(len(trial["prefills"]), 4)
        # Slot 0 should have waited for slots 1, 2, 3 prefills (3 * 200 ms).
        self.assertAlmostEqual(trial["requests"][0]["prefill_wait_ms"], 600.0, places=2)
        self.assertEqual(trial["requests"][0]["proposed_drafts_basis"], "qe_draft_stats")
        self.assertEqual(trial["run"]["verify_rows_exact_source"], "qe_debug_last_batch")
        self.assertIsNotNone(trial["run"]["expert_cache_delta"])
        self.assertGreater(trial["run"]["expert_cache_delta"]["dec_miss"], 0)
        self.assertTrue(all(s["verify_rows_exact"] for s in trial["steps"]))
        summary = p0_report.summarize_trial(trial)
        self.assertGreater(summary["decode_only_tps"], summary["agg_gen_tps"])
        self.assertGreater(summary["prefill_wait_ms"]["mid_decode_prefill_ms"], 0.0)
        # Active batch size must vary (staggered arrivals & departures).
        nsgs = {s["active_segments"] for s in trial["steps"]}
        self.assertGreaterEqual(len(nsgs), 3)

        # Fallback path when optional draft/batch symbols are absent.
        class BareLib:
            pass

        clock_fb = FakeClock()
        eng_fb = MockEngine(clock_fb, prefill_ms=20.0, step_ms=10.0, k_accept=1)
        eng_fb.lib = BareLib()
        fb_trial = p0_direct.run_trial(
            eng_fb,
            self.manifest,
            self.tokens,
            scenario="decode_sync",
            tier="short",
            arm="fast_step_batch",
            k=1,
            n=2,
            repeat=0,
            order_label="forward",
            stop_policy="ignore_eos_to_max_tokens",
            stops={248046},
            clock_ns=clock_fb,
        )
        self.assertEqual(fb_trial["requests"][0]["proposed_drafts_basis"], "upper_bound_k")
        self.assertEqual(fb_trial["run"]["verify_rows_exact_source"], "estimate")
        self.assertIsNone(fb_trial["run"]["expert_cache_delta"])

    def test_direct_prefix_reuse_hits_exact_shared_boundary(self) -> None:
        clock = FakeClock()
        plen = self.manifest["tiers"]["prefix"]["shared_prefix_tokens"]
        eng = MockEngine(clock, prefill_ms=50.0, step_ms=5.0, shared_prefix_len=plen, k_accept=0)
        trial = p0_direct.run_trial(
            eng,
            self.manifest,
            self.tokens,
            scenario="prefix_reuse",
            tier="prefix",
            arm="fast_step_batch",
            k=0,
            n=4,
            repeat=0,
            order_label="forward",
            stop_policy="ignore_eos_to_max_tokens",
            stops={248046},
            clock_ns=clock,
        )
        summary = p0_report.summarize_trial(trial)
        self.assertEqual(summary["cache_mismatches"], [])
        self.assertTrue(all(r["cached_tokens"] == plen for r in trial["requests"]))

    def test_direct_reference_comparison_catches_token_and_logit_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref_path = Path(td) / "ref.jsonl"
            c1 = FakeClock()
            base = p0_direct.run_trial(
                MockEngine(c1, k_accept=0, token_bias=0),
                self.manifest,
                self.tokens,
                scenario="decode_sync",
                tier="short",
                arm="native_step_batch",
                k=0,
                n=1,
                repeat=0,
                order_label="forward",
                stop_policy="ignore_eos_to_max_tokens",
                stops={248046},
                audit_logits=True,
                clock_ns=c1,
            )
            p0_direct.write_trial_jsonl(base, ref_path)
            self.assertEqual(p0_direct.compare_with_reference(base, ref_path), [])

            c2 = FakeClock()
            bad = p0_direct.run_trial(
                MockEngine(c2, k_accept=0, token_bias=7),
                self.manifest,
                self.tokens,
                scenario="decode_sync",
                tier="short",
                arm="fast_step_batch",
                k=0,
                n=1,
                repeat=0,
                order_label="forward",
                stop_policy="ignore_eos_to_max_tokens",
                stops={248046},
                audit_logits=True,
                clock_ns=c2,
            )
            errs = p0_direct.compare_with_reference(bad, ref_path)
            self.assertTrue(any("output_sha256" in e for e in errs))
            self.assertTrue(any("logit_row_sha256" in e for e in errs))

            # Missing logit audit on candidate must fail comparison too.
            c3 = FakeClock()
            no_audit = p0_direct.run_trial(
                MockEngine(c3, k_accept=0, token_bias=0),
                self.manifest,
                self.tokens,
                scenario="decode_sync",
                tier="short",
                arm="fast_step_batch",
                k=0,
                n=1,
                repeat=0,
                order_label="forward",
                stop_policy="ignore_eos_to_max_tokens",
                stops={248046},
                audit_logits=False,
                clock_ns=c3,
            )
            errs2 = p0_direct.compare_with_reference(no_audit, ref_path)
            self.assertTrue(any("logit_row_sha256" in e for e in errs2))

    def test_broker_mock_sse_explicit_request_id_and_prefix_reuse(self) -> None:
        seen_ids: list[str] = []
        seen_lock = threading.Lock()
        plen = self.manifest["tiers"]["prefix"]["shared_prefix_tokens"]
        warmed = {"prefix": False}

        class MockSSE(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                req_id = self.headers.get("X-Request-Id", "")
                with seen_lock:
                    seen_ids.append(req_id)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                is_warmup = ":warmup:" in req_id
                cached = plen if (not is_warmup and warmed["prefix"]) else 0
                if is_warmup:
                    warmed["prefix"] = True

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for tok_i in range(1 if is_warmup else 3):
                    chunk = {
                        "choices": [{"delta": {"reasoning_content": f"t{tok_i} "}}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                final = {
                    "choices": [{"delta": {}}],
                    "usage": {
                        "prompt_tokens": plen + 35,
                        "completion_tokens": 1 if is_warmup else 3,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                }
                self.wfile.write(f"data: {json.dumps(final)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        with ThreadingHTTPServer(("127.0.0.1", 0), MockSSE) as srv:
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                reqs = self.manifest["scenarios"]["prefix_reuse"]["prefix"]["4"]["requests"]
                msgs = {r["task_id"]: [{"role": "user", "content": r["task_id"]}] for r in reqs}
                trial = p0_broker.run_broker_trial(
                    self.manifest,
                    msgs,
                    base_url=f"http://127.0.0.1:{srv.server_port}/v1",
                    model="local",
                    scenario="prefix_reuse",
                    tier="prefix",
                    arm="fast_step_batch",
                    k=1,
                    n=4,
                    repeat=0,
                    order_label="forward",
                    stop_policy="eos_or_max_tokens",
                )
            finally:
                srv.shutdown()

        # Identical prompt/output lengths across all 4 requests still join uniquely via request_id.
        self.assertEqual(len(trial["requests"]), 4)
        self.assertTrue(any(":warmup:" in rid for rid in seen_ids))
        self.assertEqual(len({r["request_id"] for r in trial["requests"]}), 4)
        summary = p0_report.summarize_trial(trial)
        self.assertEqual(summary["cache_mismatches"], [])
        self.assertEqual(len(trial["requests"][0]["itl_ms"]), 2)

    def test_report_repeat_spread_and_arm_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "runs.jsonl"
            for rep, order, arm, step_ms in [
                (0, "forward", "native_step_batch", 10.0),
                (0, "forward", "fast_step_batch", 8.0),
                (1, "reversed", "fast_step_batch", 8.1),
                (1, "reversed", "native_step_batch", 10.2),
            ]:
                c = FakeClock()
                tr = p0_direct.run_trial(
                    MockEngine(c, prefill_ms=10.0, step_ms=step_ms, k_accept=0),
                    self.manifest,
                    self.tokens,
                    scenario="decode_sync",
                    tier="short",
                    arm=arm,
                    k=0,
                    n=2,
                    repeat=rep,
                    order_label=order,
                    stop_policy="ignore_eos_to_max_tokens",
                    stops={248046},
                    clock_ns=c,
                )
                p0_direct.write_trial_jsonl(tr, p, append=True)

            loaded = p0_report.load_trials([p], required_fields=self.manifest["telemetry_fields"])
            summaries = [p0_report.summarize_trial(t) for t in loaded]
            groups = p0_report.summarize_repeats(summaries)
            comps = p0_report.compare_arms(groups, summaries, "native_step_batch", "fast_step_batch")
            self.assertEqual(len(comps), 1)
            self.assertTrue(comps[0]["exceeds_variation"])
            self.assertTrue(comps[0]["equivalent"])
            self.assertFalse(comps[0]["logits_verified"])
            self.assertGreater(comps[0]["gain_pct"], 15.0)
            self.assertEqual(comps[0]["verdict"], "faster")
            self.assertLess(comps[0]["itl_p95_change_pct"], 0.0)

            def verdict(items):
                grouped = p0_report.summarize_repeats(items)
                return p0_report.compare_arms(grouped, items, "native_step_batch", "fast_step_batch")[0]

            single = verdict(summaries[:2])
            self.assertIsNone(single["exceeds_variation"])
            self.assertEqual(single["verdict"], "needs_repeats")
            next(iter(summaries[1]["by_task"].values()))["output_sha256"] = "changed"
            self.assertEqual(verdict(summaries)["verdict"], "outputs_differ")

    def test_plan_alternates_abba_order_and_respects_native_step_n1(self) -> None:
        plan = p0_plan.build_plan(
            mode="direct",
            tiers=["short", "prefix"],
            scenarios=["decode_sync", "prefix_reuse"],
            ks=[0, 1],
            ns=[1, 2],
            arms=["native_step", "native_step_batch", "fast_step_batch"],
            repeats=2,
            out_dir=Path("build/p0-runs"),
            sm86_arm="inp8+hu7",
            base_url="http://127.0.0.1:18472/v1",
            model="local",
            stop_policy="eos_or_max_tokens",
            audit_logits=True,
        )
        n2_arms = {x["arm"] for x in plan if x["n"] == 2}
        self.assertNotIn("native_step", n2_arms)
        # Repeat 0 is forward, repeat 1 is reversed.
        n1_k0 = [
            x["arm"]
            for x in plan
            if x["scenario"] == "decode_sync" and x["n"] == 1 and x["k"] == 0
        ]
        self.assertEqual(
            n1_k0,
            [
                "native_step",
                "native_step_batch",
                "fast_step_batch",
                "fast_step_batch",
                "native_step_batch",
                "native_step",
            ],
        )
        # audit_logits only attached on n=1, k=0.
        for x in plan:
            has_audit = "--audit-logits" in x["cmd"]
            self.assertEqual(has_audit, x["n"] == 1 and x["k"] == 0)


if __name__ == "__main__":
    unittest.main()
