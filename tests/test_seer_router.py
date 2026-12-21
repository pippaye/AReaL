# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for SEER online length-aware routing."""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_seer_module():
    """Load areal.infra.seer_router cleanly even in minimal stdlib-only envs."""
    try:
        from areal.infra import seer_router

        return seer_router
    except ImportError:
        import logging

        # Stub lightweight areal.utils.logging when optional deps aren't installed.
        areal_pkg = sys.modules.setdefault("areal", types.ModuleType("areal"))
        areal_pkg.__path__ = [str(ROOT / "areal")]
        utils_pkg = sys.modules.setdefault(
            "areal.utils", types.ModuleType("areal.utils")
        )
        log_mod = types.ModuleType("areal.utils.logging")
        log_mod.getLogger = logging.getLogger
        sys.modules["areal.utils.logging"] = log_mod
        utils_pkg.logging = log_mod

        spec = importlib.util.spec_from_file_location(
            "areal.infra.seer_router", ROOT / "areal/infra/seer_router.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules["areal.infra.seer_router"] = mod
        spec.loader.exec_module(mod)
        return mod


seer = _load_seer_module()
SeerRouter = seer.SeerRouter
derive_max_running_per_worker = seer.derive_max_running_per_worker


class TestSeerRouter(unittest.IsolatedAsyncioTestCase):
    def test_derive_max_running_per_worker(self):
        self.assertEqual(derive_max_running_per_worker(16, {"max_num_seqs": 256}), 16)
        self.assertEqual(
            derive_max_running_per_worker(
                None, {"max_running_requests": 48, "max_num_seqs": 256}
            ),
            48,
        )
        self.assertEqual(derive_max_running_per_worker(None, {"max_num_seqs": 64}), 64)
        self.assertEqual(derive_max_running_per_worker(None, {}), 32)

    async def test_cross_dp_spreading(self):
        router = SeerRouter(
            ["10.0.0.1:8000", "10.0.0.2:8000", "10.0.0.3:8000", "10.0.0.4:8000"],
            probe_k=2,
            max_running_per_worker=4,
        )
        assigned = []
        for idx in range(4):
            w, _ = await router.acquire(
                attempt_id=f"a{idx}",
                logical_rid=f"r{idx}",
                prompt_id="p1",
                sample_idx=idx,
            )
            assigned.append(w)
        self.assertEqual(sorted(assigned), [0, 1, 2, 3])
        for idx in range(4):
            router.complete(attempt_id=f"a{idx}", completion_tokens=200)

    async def test_probe_first_and_lpt_admission(self):
        router = SeerRouter(
            ["10.0.0.1:8000"],
            probe_k=1,
            max_running_per_worker=1,
        )
        # Teach prompt length histories: p_long=4000, p_short=200
        w, _ = await router.acquire(
            attempt_id="seed_l", logical_rid="seed_l", prompt_id="p_long", sample_idx=0
        )
        self.assertEqual(w, 0)
        router.complete(attempt_id="seed_l", completion_tokens=4000)

        await router.acquire(
            attempt_id="seed_s", logical_rid="seed_s", prompt_id="p_short", sample_idx=0
        )
        router.complete(attempt_id="seed_s", completion_tokens=200)

        # Saturate the single slot
        await router.acquire(
            attempt_id="busy", logical_rid="busy", prompt_id="p_busy", sample_idx=0
        )

        order: list[str] = []

        async def _wait_req(name: str, prompt_id: str, sample_idx: int):
            await router.acquire(
                attempt_id=name,
                logical_rid=name,
                prompt_id=prompt_id,
                sample_idx=sample_idx,
            )
            order.append(name)
            await asyncio.sleep(0)
            router.complete(attempt_id=name, completion_tokens=100)

        t_short = asyncio.create_task(_wait_req("short_nonprobe", "p_short", 1))
        await asyncio.sleep(0.01)
        t_long = asyncio.create_task(_wait_req("long_nonprobe", "p_long", 1))
        await asyncio.sleep(0.01)
        t_probe = asyncio.create_task(_wait_req("new_probe", "p_new", 0))
        await asyncio.sleep(0.01)

        # Release the busy slot; expect probe first, then LPT (long before short)
        router.complete(attempt_id="busy", completion_tokens=100)
        await asyncio.gather(t_short, t_long, t_probe)
        self.assertEqual(order, ["new_probe", "long_nonprobe", "short_nonprobe"])
        stats = router.get_stats()
        self.assertEqual(stats["queued_waits"], 3)
        self.assertGreaterEqual(stats["lpt_dispatches"], 2)

    async def test_multiturn_session_stickiness_and_continuation_bypass(self):
        router = SeerRouter(
            ["10.0.0.1:8000", "10.0.0.2:8000"],
            probe_k=1,
            max_running_per_worker=1,
        )
        w1, _ = await router.acquire(
            attempt_id="t1",
            logical_rid="r1",
            prompt_id="p_mt",
            session_id="sess-1",
            sample_idx=0,
        )
        router.complete(attempt_id="t1", completion_tokens=300)

        # Saturate both workers with unrelated requests
        await router.acquire(attempt_id="b0", logical_rid="b0", prompt_id="pb0")
        await router.acquire(attempt_id="b1", logical_rid="b1", prompt_id="pb1")

        # Turn 2 of sess-1 must bypass admission queue (no deadlock) and stick to w1
        w2, _ = await asyncio.wait_for(
            router.acquire(
                attempt_id="t2",
                logical_rid="r2",
                prompt_id="p_mt",
                session_id="sess-1",
                sample_idx=0,
            ),
            timeout=1.0,
        )
        self.assertEqual(w2, w1)
        router.complete(attempt_id="t2", completion_tokens=700)
        router.release_session("sess-1")

        # Prompt history should now reflect accumulated multi-turn total (300 + 700 = 1000)
        self.assertAlmostEqual(
            router._estimate_prompt_tokens("p_mt", time.monotonic()), 1000.0
        )
        router.complete(attempt_id="b0", completion_tokens=10)
        router.complete(attempt_id="b1", completion_tokens=10)

    async def test_live_load_snapshot_kv_avoidance_and_fallback(self):
        snapshots = {
            "10.0.0.1:8000": {
                "kv_cache_usage": 0.92,
                "running_output_tokens": {"cmpl-att1-0": 2400},
            },
            "10.0.0.2:8000": {
                "kv_cache_usage": 0.25,
                "running_output_tokens": {},
            },
        }

        async def _fetch(addr: str):
            return snapshots[addr]

        router = SeerRouter(
            ["10.0.0.1:8000", "10.0.0.2:8000"],
            probe_k=1,
            max_running_per_worker=4,
            load_fetcher=_fetch,
        )
        await router.refresh_worker_loads()
        # High-KV worker 0 must be avoided in favor of worker 1
        w, _ = await router.acquire(
            attempt_id="att2", logical_rid="r2", prompt_id="p_kv", sample_idx=0
        )
        self.assertEqual(w, 1)
        # Normalized cmpl-att1-0 -> att1 must be visible
        self.assertEqual(router._live_generated_tokens("att1", time.monotonic()), 2400.0)
        router.complete(attempt_id="att2", completion_tokens=500)

        # Failing fetcher must not raise or corrupt state
        async def _broken_fetch(_addr: str):
            raise TimeoutError("simulated timeout")

        router._load_fetcher = _broken_fetch
        await router.refresh_worker_loads()
        self.assertEqual(router._worker_kv_usage[1], 0.25)

    async def test_ema_calibration(self):
        router = SeerRouter(["10.0.0.1:8000"], default_est_tokens=1000.0, est_decode_tps=40.0)
        router._observe_completion(completion_tokens=2000, elapsed_s=20.0)
        self.assertGreater(router._default_est_tokens, 1000.0)
        self.assertGreater(router._est_decode_tps, 40.0)

    async def test_cost_aware_rebalance(self):
        aborted_calls: list[tuple[str, str]] = []

        async def _abort(addr: str, attempt_id: str):
            aborted_calls.append((addr, attempt_id))

        async def _noop_fetch(_addr: str):
            return {}

        router = SeerRouter(
            ["10.0.0.1:8000", "10.0.0.2:8000"],
            probe_k=0,
            max_running_per_worker=8,
            default_est_tokens=3000.0,
            rebalance_min_token_diff=2048.0,
            load_fetcher=_noop_fetch,
            abort_fn=_abort,
        )
        # Place two tasks on worker 0 and none on worker 1
        router._preferred_workers["l1"] = 0
        await router.acquire(attempt_id="a1", logical_rid="l1", prompt_id="p1")
        router._preferred_workers["l2"] = 0
        await router.acquire(attempt_id="a2", logical_rid="l2", prompt_id="p2")

        # Age both tasks past _REBALANCE_MIN_RUNTIME_S; a2 is newer so it must be picked
        now = time.monotonic()
        router._active["a1"].start_ts = now - 20.0
        router._active["a2"].start_ts = now - 8.0

        moved = await router.rebalance_once()
        self.assertTrue(moved)
        self.assertEqual(aborted_calls, [("10.0.0.1:8000", "a2")])

        # Complete aborted attempt and re-acquire same logical_rid -> lands on worker 1
        router.complete(attempt_id="a2", completion_tokens=100, aborted=True, final=False)
        new_w, _ = await router.acquire(attempt_id="a2_retry", logical_rid="l2", prompt_id="p2")
        self.assertEqual(new_w, 1)
        router.complete(attempt_id="a2_retry", completion_tokens=500)
        router.complete(attempt_id="a1", completion_tokens=500)

    def test_build_seer_router_app_resolves_request_type_hints(self):
        import sys
        import types
        from typing import get_type_hints

        router = SeerRouter(["10.0.0.1:8000"])
        registered = []

        class _FakeRequest:
            pass

        class _FakeFastAPI:
            def __init__(self, **_kwargs):
                self.routes = registered

            def get(self, path):
                def _dec(fn):
                    registered.append((path, fn))
                    return fn

                return _dec

            def post(self, path):
                def _dec(fn):
                    registered.append((path, fn))
                    return fn

                return _dec

        prev_fastapi = sys.modules.get("fastapi")
        prev_mod_fastapi = seer.FastAPI
        prev_mod_request = seer.Request
        try:
            if prev_mod_fastapi is None or prev_mod_request is None:
                fake_mod = types.ModuleType("fastapi")
                fake_mod.FastAPI = _FakeFastAPI
                fake_mod.Request = _FakeRequest
                sys.modules["fastapi"] = fake_mod
            app = seer.build_seer_router_app(router)
            self.assertIsNotNone(app)
            if registered:
                for _path, handler in registered:
                    hints = get_type_hints(handler)
                    if "request" in hints:
                        self.assertIs(hints["request"], _FakeRequest)
            else:
                for route in getattr(app, "routes", ()):
                    endpoint = getattr(route, "endpoint", None)
                    if endpoint is not None:
                        get_type_hints(endpoint)
        finally:
            seer.FastAPI = prev_mod_fastapi
            seer.Request = prev_mod_request
            if prev_fastapi is None:
                sys.modules.pop("fastapi", None)
            else:
                sys.modules["fastapi"] = prev_fastapi

    def test_config_default_off_and_validation(self):
        try:
            from areal.api.cli_args import InferenceEngineConfig, SeerRouterConfig
        except ImportError:
            self.skipTest("Full AReaL dependencies not installed in local env")
        cfg = InferenceEngineConfig()
        self.assertFalse(cfg.seer_router.enable)
        self.assertEqual(cfg.seer_router.probe_k, 2)
        with self.assertRaises(ValueError):
            SeerRouterConfig(probe_k=-1)
        with self.assertRaises(ValueError):
            SeerRouterConfig(rebalance_min_token_diff=0.0)


if __name__ == "__main__":
    unittest.main()
