# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for RollPacker scheduling, selection, cancellation, and workflow."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import math
import sys
import types
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _ensure_rollpacker_importable():
    """Allow importing areal.rollpacker.* in minimal environments without torch."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if "areal" not in sys.modules:
        try:
            import areal  # noqa: F401
        except ImportError:
            pkg = types.ModuleType("areal")
            pkg.__path__ = [str(ROOT / "areal")]
            sys.modules["areal"] = pkg


_ensure_rollpacker_importable()

from areal.rollpacker import (  # noqa: E402
    REQUEST_HEADER,
    SCOPE_HEADER,
    FirstN,
    PromptStream,
    RollPackerScopeClosed,
    ScopeCancellationMiddleware,
    ScopeCancellationRegistry,
    collect_first_and_cancel,
    require_version,
    rollpacker_scope,
)


class _FakeSampler:
    def __init__(self) -> None:
        self.epochs: list[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epochs.append(epoch)


class _FakeLoader:
    """Minimal stateful dataloader matching PromptLoader protocol."""

    def __init__(self, rows: list[dict[str, Any]], batch_size: int, drop_last: bool = True):
        self._rows = list(rows)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.sampler = _FakeSampler()
        self._cursor = 0
        self._n_batches = (
            len(self._rows) // batch_size
            if drop_last
            else (len(self._rows) + batch_size - 1) // batch_size
        )

    def __len__(self) -> int:
        return self._n_batches

    def __iter__(self):
        while self._cursor + self.batch_size <= len(self._rows):
            batch = self._rows[self._cursor : self._cursor + self.batch_size]
            self._cursor += self.batch_size
            yield batch
        self._cursor = 0

    def state_dict(self) -> dict[str, Any]:
        return {"cursor": self._cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._cursor = int(state["cursor"])


class _FakeTensor:
    """Minimal tensor-like object for offline _validate_sample tests without torch."""

    def __init__(self, values: list[float]):
        self._values = list(values)

    def numel(self) -> int:
        return len(self._values)

    def detach(self) -> _FakeTensor:
        return self

    def float(self) -> _FakeTensor:
        return self

    def reshape(self, *_args: int) -> _FakeTensor:
        return self

    def tolist(self) -> list[float]:
        return list(self._values)

    def sum(self) -> _FakeTensor:
        return _FakeTensor([sum(self._values)])

    def item(self) -> float:
        return float(self._values[0])


def _make_tensor(values: Any):
    """Return a real torch.Tensor when torch is installed, else _FakeTensor."""
    try:
        import torch

        return torch.tensor(values)
    except ImportError:
        flat = values[0] if (isinstance(values, list) and values and isinstance(values[0], list)) else values
        return _FakeTensor(flat)


def _load_workflow_module():
    """Import areal.rollpacker.workflow even if torch is not installed locally."""
    existing = sys.modules.get("areal.rollpacker.workflow")
    if existing is not None and hasattr(existing, "PackedGroupedRolloutWorkflow"):
        return existing
    try:
        from areal.rollpacker import workflow as wf_mod

        return wf_mod
    except ImportError:
        sys.modules.pop("areal.rollpacker.workflow", None)
        api_mod = types.ModuleType("areal.api")

        class _RolloutWorkflow:
            pass

        class _InferenceEngine:
            pass

        api_mod.RolloutWorkflow = _RolloutWorkflow
        api_mod.InferenceEngine = _InferenceEngine
        sys.modules["areal.api"] = api_mod

        utils_pkg = types.ModuleType("areal.utils")
        utils_pkg.__path__ = [str(ROOT / "areal/utils")]
        data_mod = types.ModuleType("areal.utils.data")

        def _fake_concat(items: list[dict[str, Any]]) -> dict[str, Any]:
            if not items:
                return {}
            return {k: [item[k] for item in items] for k in items[0]}

        data_mod.concat_padded_tensors = _fake_concat
        sys.modules["areal.utils"] = utils_pkg
        sys.modules["areal.utils.data"] = data_mod
        utils_pkg.data = data_mod

        spec = importlib.util.spec_from_file_location(
            "areal.rollpacker.workflow", ROOT / "areal/rollpacker/workflow.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules["areal.rollpacker.workflow"] = mod
        spec.loader.exec_module(mod)
        return mod


class TestPromptStream(unittest.TestCase):
    def test_short_long_tail_rounds_cover_epoch_exactly_once(self):
        # 20 rows, batch_size=4 -> 5 steps per epoch, extra_prompts=2
        rows = [{"id": i} for i in range(20)]
        loader = _FakeLoader(rows, batch_size=4, drop_last=True)
        stream = PromptStream(
            loader,
            max_steps=5,
            extra_prompts=2,
            group_size=4,
            extra_samples=2,
        )

        seen_ids: list[int] = []
        round_types: list[tuple[int, int, bool]] = []
        for _ in range(5):
            r = stream.reserve()
            round_types.append((len(r.prompts), r.n_deferred, r.speculative))
            # Pick the first 4 prompts as winners (deferring the last 2 on speculative rounds)
            winners = {p.ordinal for p in r.prompts[:4]}
            for p in r.prompts:
                if p.ordinal in winners:
                    seen_ids.append(p.data["id"])
            stream.commit(winners)

        # Round 0: speculative (6 fresh, 0 deferred) -> 2 deferred
        # Round 1: speculative (6 fresh, 0 deferred) -> 4 deferred
        # Round 2: long round (4 deferred, 0 fresh, non-speculative) -> 0 deferred
        # Round 3: speculative (6 fresh, 0 deferred) -> 2 deferred
        # Round 4: tail flush (2 deferred + 2 fresh = 4, non-speculative) -> 0 deferred
        self.assertEqual(
            round_types,
            [
                (6, 0, True),
                (6, 0, True),
                (4, 4, False),
                (6, 0, True),
                (4, 2, False),
            ],
        )
        self.assertEqual(sorted(seen_ids), list(range(20)))
        self.assertEqual(stream.completed_steps, 5)

    def test_checkpoint_save_restore_roundtrip(self):
        rows = [{"id": i} for i in range(20)]
        loader1 = _FakeLoader(rows, batch_size=4, drop_last=True)
        stream1 = PromptStream(
            loader1, max_steps=5, extra_prompts=2, group_size=4, extra_samples=1
        )

        seen_part1: list[int] = []
        for _ in range(2):
            r = stream1.reserve()
            winners = {p.ordinal for p in r.prompts[:4]}
            seen_part1.extend(p.data["id"] for p in r.prompts if p.ordinal in winners)
            stream1.commit(winners)

        ckpt = stream1.state_dict()
        self.assertEqual(ckpt["completed_steps"], 2)
        self.assertEqual(len(ckpt["deferred"]), 4)

        # Restore into a fresh loader + PromptStream and finish the epoch
        loader2 = _FakeLoader(rows, batch_size=4, drop_last=True)
        stream2 = PromptStream(
            loader2, max_steps=5, extra_prompts=2, group_size=4, extra_samples=1
        )
        stream2.load_state_dict(ckpt)
        self.assertEqual(stream2.completed_steps, 2)

        seen_part2: list[int] = []
        for _ in range(3):
            r = stream2.reserve()
            winners = {p.ordinal for p in r.prompts[:4]}
            seen_part2.extend(p.data["id"] for p in r.prompts if p.ordinal in winners)
            stream2.commit(winners)

        self.assertEqual(sorted(seen_part1 + seen_part2), list(range(20)))

        # Mismatched recipe must be rejected on load
        stream_bad = PromptStream(
            _FakeLoader(rows, batch_size=4, drop_last=True),
            max_steps=5,
            extra_prompts=3,
            group_size=4,
            extra_samples=1,
        )
        with self.assertRaises(ValueError):
            stream_bad.load_state_dict(ckpt)

    def test_reservation_and_commit_guards(self):
        rows = [{"id": i} for i in range(12)]
        stream = PromptStream(
            _FakeLoader(rows, batch_size=4, drop_last=True),
            max_steps=3,
            extra_prompts=2,
            group_size=4,
            extra_samples=0,
        )
        r = stream.reserve()
        with self.assertRaises(RuntimeError):
            stream.reserve()
        with self.assertRaises(RuntimeError):
            stream.state_dict()
        with self.assertRaises(ValueError):
            stream.commit({r.prompts[0].ordinal})  # incomplete batch
        with self.assertRaises(ValueError):
            stream.commit({999, 998, 997, 996})  # unknown ordinals


class TestSelectionAndCancellation(unittest.IsolatedAsyncioTestCase):
    def test_first_n_and_require_version(self):
        sel = FirstN[str](2)
        self.assertTrue(sel.observe(5, "five"))
        self.assertFalse(sel.observe(1, None))
        self.assertTrue(sel.observe(2, "two"))
        self.assertFalse(sel.observe(0, "zero"))  # already full
        self.assertEqual(sel.selected(require_full=True), {2: "two", 5: "five"})
        with self.assertRaises(ValueError):
            sel.observe(5, "dup")

        require_version(3, [3, 3, 3])
        with self.assertRaises(RuntimeError):
            require_version(3, [3, 2])

    async def test_collect_first_and_cancel_aborts_slow_losers(self):
        cancelled: list[int] = []

        async def run_slot(slot: int) -> str:
            if slot < 2:
                await asyncio.sleep(0.01 * (slot + 1))
                return f"ok-{slot}"
            try:
                await asyncio.sleep(10.0)
                return f"late-{slot}"
            except asyncio.CancelledError:
                cancelled.append(slot)
                raise

        selected = await collect_first_and_cancel(
            [0, 1, 2, 3],
            target=2,
            run=run_slot,
            cleanup_timeout=2.0,
            require_full=True,
        )
        self.assertEqual(selected, {0: "ok-0", 1: "ok-1"})
        self.assertEqual(sorted(cancelled), [2, 3])

    async def test_collect_first_and_cancel_timeout_on_stuck_loser(self):
        release = asyncio.Event()

        async def run_slot(slot: int) -> str:
            if slot == 0:
                return "fast"
            while not release.is_set():
                try:
                    await asyncio.sleep(0.5)
                except asyncio.CancelledError:
                    # Intentionally ignore cancel until released
                    pass
            return "stuck"

        try:
            with self.assertRaises(TimeoutError):
                await collect_first_and_cancel(
                    [0, 1],
                    target=1,
                    run=run_slot,
                    cleanup_timeout=0.05,
                    require_full=True,
                )
        finally:
            release.set()
            await asyncio.sleep(0.02)

    async def test_scope_registry_fence_and_cancel_idempotency(self):
        reg = ScopeCancellationRegistry()
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        confirmed = 0

        async def worker():
            entered.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        task = asyncio.create_task(reg.run("run1:rollout:2", worker))
        await entered.wait()

        # Closing scope 2 closes <= 2, leaves scope 3 open
        reg.close("run1:rollout:2")
        self.assertTrue(reg.is_closed("run1:rollout:1"))
        self.assertTrue(reg.is_closed("run1:rollout:2"))
        self.assertFalse(reg.is_closed("run1:rollout:3"))

        with self.assertRaises(RollPackerScopeClosed):
            await reg.run("run1:rollout:2", worker)

        async def confirm():
            nonlocal confirmed
            confirmed += 1

        ack1 = await reg.cancel("run1:rollout:2", timeout=2.0, confirm=confirm)
        self.assertTrue(ack1["quiesced"])
        self.assertEqual(ack1["cancelled_tasks"], 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(confirmed, 1)

        # Idempotent retry returns cached ack without re-running confirm
        ack2 = await reg.cancel("run1:rollout:2", timeout=2.0, confirm=confirm)
        self.assertEqual(ack2, ack1)
        self.assertEqual(confirmed, 1)
        await asyncio.gather(task, return_exceptions=True)

    async def test_scope_middleware_tracks_requests_and_returns_409(self):
        reg = ScopeCancellationRegistry()
        req_ids: dict[str, set[str]] = {}

        async def dummy_app(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = ScopeCancellationMiddleware(dummy_app, reg, req_ids)

        async def recv():
            return {"type": "http.request", "body": b""}

        # Open scope: passes through and records request_id
        msgs: list[dict[str, Any]] = []

        async def send(msg):
            msgs.append(msg)

        open_scope = {
            "type": "http",
            "path": "/v1/completions",
            "headers": [
                (SCOPE_HEADER.encode(), b"r1:rollout:1"),
                (REQUEST_HEADER.encode(), b"req-abc"),
            ],
        }
        await mw(open_scope, recv, send)
        self.assertEqual(msgs[0]["status"], 200)
        self.assertEqual(req_ids, {"r1:rollout:1": {"req-abc"}})

        # Closed scope: returns 409 if starlette is available
        reg.close("r1:rollout:1")
        if importlib.util.find_spec("starlette") is not None:
            msgs409: list[dict[str, Any]] = []

            async def send409(msg):
                msgs409.append(msg)

            await mw(open_scope, recv, send409)
            self.assertEqual(msgs409[0]["status"], 409)


class TestPackedWorkflow(unittest.IsolatedAsyncioTestCase):
    def test_validate_sample_checks_finite_mask_and_version(self):
        wf_mod = _load_workflow_module()
        validate = wf_mod._validate_sample

        good = {
            "rewards": _FakeTensor([1.0]),
            "loss_mask": _FakeTensor([0, 0, 1, 1]),
            "versions": _FakeTensor([-1, -1, 5, 5]),
        }
        self.assertTrue(validate(good, expected_version=5))
        self.assertFalse(validate(None, expected_version=5))
        self.assertFalse(
            validate(
                {**good, "rewards": _FakeTensor([math.nan])},
                expected_version=5,
            )
        )
        self.assertFalse(
            validate(
                {**good, "loss_mask": _FakeTensor([0, 0, 0, 0])},
                expected_version=5,
            )
        )
        with self.assertRaises(RuntimeError):
            validate(good, expected_version=6)

    async def test_packed_grouped_workflow_races_samples_and_sets_scope(self):
        wf_mod = _load_workflow_module()
        PackedGroupedRolloutWorkflow = wf_mod.PackedGroupedRolloutWorkflow

        observed_scopes: list[str | None] = []
        cancelled_slots = 0
        call_idx = 0

        class _DummyChild:
            async def arun_episode(self, _engine, _data):
                nonlocal call_idx, cancelled_slots
                idx = call_idx
                call_idx += 1
                observed_scopes.append(rollpacker_scope.get())
                if idx < 2:
                    await asyncio.sleep(0.01 * (idx + 1))
                    return {
                        "rewards": _make_tensor([float(idx + 1)]),
                        "loss_mask": _make_tensor([[0, 1]]),
                        "versions": _make_tensor([[-1, 0]]),
                    }
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    cancelled_slots += 1
                    raise

        wf = PackedGroupedRolloutWorkflow(
            _DummyChild(),
            group_size=2,
            logger=logging.getLogger("test_rollpacker"),
            extra_samples=2,
            expected_version=0,
            cleanup_timeout=2.0,
            scope="run:rollout:7",
        )
        self.assertIsNone(rollpacker_scope.get())
        res = await wf.arun_episode(None, {"prompt": "hi"})
        self.assertIsNone(rollpacker_scope.get())
        self.assertIsNotNone(res)
        self.assertEqual(len(res["rewards"]), 2)
        self.assertEqual(cancelled_slots, 2)
        self.assertEqual(observed_scopes, ["run:rollout:7"] * 4)


class TestRollPackerConfigDefaults(unittest.TestCase):
    def test_default_disabled(self):
        # Parse dataclass defaults directly via AST/exec fallback if full cli_args
        # deps (torch) are absent locally.
        try:
            from areal.api.cli_args import RollPackerConfig

            cfg = RollPackerConfig()
            self.assertFalse(cfg.enable)
            self.assertEqual(cfg.extra_prompts, 0)
            self.assertEqual(cfg.extra_samples, 0)
            self.assertGreater(cfg.cleanup_timeout, 0)
        except ImportError:
            src = (ROOT / "areal/api/cli_args.py").read_text(encoding="utf-8")
            self.assertIn("class RollPackerConfig:", src)
            self.assertIn("enable: bool = field(", src)
            self.assertIn("default=False", src)

    def test_attach_rollpacker_middleware_handles_prebuilt_stack(self):
        import ast

        src = (ROOT / "areal/engine/vllm_ext/areal_vllm_server.py").read_text(
            encoding="utf-8"
        )
        tree = ast.parse(src)
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_attach_rollpacker_middleware"
        )
        ns = {
            "ScopeCancellationMiddleware": ScopeCancellationMiddleware,
            "ScopeCancellationRegistry": ScopeCancellationRegistry,
        }
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<test>", "exec"), ns)
        attach = ns["_attach_rollpacker_middleware"]

        reg = ScopeCancellationRegistry()
        req_ids: dict[str, set[str]] = {}

        # Case 1: vLLM 0.20+ already built app.middleware_stack; add_middleware would raise.
        class _StartedApp:
            def __init__(self):
                self.inner = object()
                self.middleware_stack = self.inner

            def add_middleware(self, *_args, **_kwargs):
                raise RuntimeError(
                    "Cannot add middleware after an application has started"
                )

        started_app = _StartedApp()
        attach(started_app, reg, req_ids)
        self.assertIsInstance(started_app.middleware_stack, ScopeCancellationMiddleware)
        self.assertIs(started_app.middleware_stack.app, started_app.inner)

        # Case 2: middleware_stack not built yet -> delegates to add_middleware.
        class _FreshApp:
            def __init__(self):
                self.middleware_stack = None
                self.added = []

            def add_middleware(self, cls, **kwargs):
                self.added.append((cls, kwargs))

        fresh_app = _FreshApp()
        attach(fresh_app, reg, req_ids)
        self.assertEqual(len(fresh_app.added), 1)
        self.assertIs(fresh_app.added[0][0], ScopeCancellationMiddleware)
        self.assertIs(fresh_app.added[0][1]["registry"], reg)
        self.assertIs(fresh_app.added[0][1]["request_ids"], req_ids)

    def test_trainer_disables_extra_samples_on_non_speculative_rounds(self):
        import ast
        from types import SimpleNamespace

        src = (ROOT / "areal/trainer/rl_trainer.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        call_node = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "rollout_packed_round"
        )
        kw = next(k for k in call_node.keywords if k.arg == "extra_samples")
        expr = compile(ast.Expression(body=kw.value), "<rl_trainer>", "eval")

        cfg = SimpleNamespace(rollpacker=SimpleNamespace(extra_samples=2))
        short_round = SimpleNamespace(speculative=True)
        long_round = SimpleNamespace(speculative=False)

        self.assertEqual(
            eval(expr, {}, {"config": cfg, "rollpacker_round": short_round}), 2
        )
        self.assertEqual(
            eval(expr, {}, {"config": cfg, "rollpacker_round": long_round}), 0
        )


if __name__ == "__main__":
    unittest.main()
