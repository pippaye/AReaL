# SPDX-License-Identifier: Apache-2.0
"""SEER online context-learning request router for rollout generation.

Implements Probe-then-LPT admission, cross-DP prompt spreading, remaining-token
load balancing, multi-turn session stickiness, live vLLM load snapshots with
smooth EMA fallback, and cost-aware rebalancing.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

try:
    from fastapi import FastAPI, Request
except ImportError:  # pragma: no cover - optional for offline tests
    FastAPI = None  # type: ignore[assignment]
    Request = None  # type: ignore[assignment]

from areal.utils import logging

logger = logging.getLogger("SeerRouter")

_DEFAULT_PROBE_K = 2
_DEFAULT_MAX_RUNNING_PER_WORKER = 32
_DEFAULT_EST_TOKENS = 1500.0
_DEFAULT_EST_DECODE_TPS = 40.0
_DEFAULT_REBALANCE_MIN_TOKEN_DIFF = 2048.0
_MAX_HISTORY_PER_PROMPT = 32
_EMA_ALPHA = 0.05
_EMA_TPS_MIN_TOKENS = 256
_MIN_DECODE_TPS = 1.0
_MAX_DECODE_TPS = 1000.0
_LIVE_LOAD_TTL_S = 5.0
_LIVE_LOAD_TIMEOUT_S = 0.5
_KV_HIGH_WATERMARK = 0.85
_MONITOR_INTERVAL_S = 5.0
_REBALANCE_MIN_RUNTIME_S = 5.0
_MAX_REBALANCES_PER_REQUEST = 1
_METRICS_LOG_INTERVAL_S = 60.0

_PROM_KV_RE = re.compile(
    r"^(?:vllm:kv_cache_usage_perc|vllm:gpu_cache_usage_perc)(?:\{[^}]*\})?\s+([0-9eE.+_-]+)\s*$",
    re.MULTILINE,
)


def derive_max_running_per_worker(
    configured: int | None, server_args: dict[str, Any] | None = None
) -> int:
    """Resolve per-worker concurrency cap from SEER config or engine server args."""
    if configured is not None:
        return max(0, int(configured))
    args = server_args or {}
    for key in ("max_running_requests", "max_num_seqs"):
        val = args.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return _DEFAULT_MAX_RUNNING_PER_WORKER


def _normalize_vllm_req_id(raw_id: str) -> str:
    """Map vLLM's internal cmpl-{id}-0 / chatcmpl-{id} IDs back to external IDs."""
    rid = str(raw_id)
    if rid.startswith("cmpl-"):
        body = rid[5:]
        if body.endswith("-0"):
            body = body[:-2]
        return body
    if rid.startswith("chatcmpl-"):
        return rid[9:]
    return rid


@dataclass
class _PendingEntry:
    seq: int
    prompt_id: str | None
    is_probe: bool
    event: asyncio.Event
    admitted: bool = False
    cancelled: bool = False


@dataclass
class _ActiveTask:
    attempt_id: str
    logical_rid: str
    worker_idx: int
    prompt_id: str | None
    session_id: str | None
    start_ts: float
    rebalanceable: bool


class SeerRouter:
    """Centralized Probe-then-LPT and load-aware generation router."""

    def __init__(
        self,
        server_addrs: list[str],
        *,
        probe_k: int = _DEFAULT_PROBE_K,
        max_running_per_worker: int = _DEFAULT_MAX_RUNNING_PER_WORKER,
        default_est_tokens: float = _DEFAULT_EST_TOKENS,
        est_decode_tps: float = _DEFAULT_EST_DECODE_TPS,
        rebalance_min_token_diff: float = _DEFAULT_REBALANCE_MIN_TOKEN_DIFF,
        load_fetcher: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
        abort_fn: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        if not server_addrs:
            raise ValueError("SeerRouter requires at least one server address")
        self._addrs = list(server_addrs)
        self._probe_k = max(0, int(probe_k))
        self._max_running_per_worker = max(0, int(max_running_per_worker))
        self._default_est_tokens = max(1.0, float(default_est_tokens))
        self._est_decode_tps = max(_MIN_DECODE_TPS, float(est_decode_tps))
        self._rebalance_min_token_diff = max(1.0, float(rebalance_min_token_diff))
        self._load_fetcher = load_fetcher
        self._abort_fn = abort_fn

        self._ema_token_samples = 0
        self._ema_tps_samples = 0
        self._cursor = 0
        self._paused = False
        self._resume_event: asyncio.Event | None = None
        self._monitor_task: asyncio.Task[None] | None = None
        self._closed = False

        # Admission queue state
        self._pending: list[_PendingEntry] = []
        self._pending_seq = 0
        self._reserved = 0
        self._queued_waits = 0
        self._lpt_dispatches = 0

        # Active & stickiness state
        n = len(self._addrs)
        self._inflight = [0] * n
        self._active: dict[str, _ActiveTask] = {}
        self._preferred_workers: dict[str, int] = {}
        self._logical_workers: dict[str, int] = {}
        self._rebalance_counts: dict[str, int] = defaultdict(int)
        self._session_workers: dict[str, int] = {}
        self._session_prompt: dict[str, str] = {}
        self._session_tokens: dict[str, int] = defaultdict(int)

        # Online context-learning & live load state
        self._prompt_seen_samples: dict[str, set[str]] = defaultdict(set)
        self._prompt_completed_tokens: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=_MAX_HISTORY_PER_PROMPT)
        )
        self._worker_prompt_counts: list[dict[str, int]] = [
            defaultdict(int) for _ in range(n)
        ]
        self._worker_completed_tokens: list[int] = [0] * n
        self._live_output_tokens: dict[str, int] = {}
        self._worker_kv_usage: list[float] = [0.0] * n
        self._live_snapshot_ts = 0.0

        # Counters
        self._total_dispatches = 0
        self._remote_dispatches = 0
        self._total_rebalances = 0
        self._last_metrics_log_ts = time.monotonic()

        logger.info(
            "SeerRouter initialized workers=%d probe_k=%d max_running_per_worker=%d "
            "rebalance_min_token_diff=%.0f",
            n,
            self._probe_k,
            self._max_running_per_worker,
            self._rebalance_min_token_diff,
        )

    @property
    def server_addrs(self) -> list[str]:
        return list(self._addrs)

    def _get_resume_event(self) -> asyncio.Event:
        if self._resume_event is None:
            self._resume_event = asyncio.Event()
            if not self._paused:
                self._resume_event.set()
        return self._resume_event

    def pause(self) -> None:
        self._paused = True
        if self._resume_event is not None:
            self._resume_event.clear()

    def resume(self) -> None:
        self._paused = False
        if self._resume_event is not None:
            self._resume_event.set()
        self._wake_next_pending()

    def start_monitor(self) -> None:
        if self._monitor_task is None or self._monitor_task.done():
            self._closed = False
            self._monitor_task = asyncio.create_task(self._monitor_loop())

    async def stop_monitor(self) -> None:
        self._closed = True
        if self._monitor_task is not None and not self._monitor_task.done():
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        self._monitor_task = None

    def _global_capacity(self) -> int:
        if self._max_running_per_worker <= 0:
            return 0
        return len(self._addrs) * self._max_running_per_worker

    def _is_continuation(self, logical_rid: str, session_id: str | None) -> bool:
        if (
            logical_rid in self._preferred_workers
            or logical_rid in self._logical_workers
        ):
            return True
        if session_id is not None and session_id in self._session_workers:
            return True
        return False

    def _register_probe(self, prompt_id: str | None, sample_key: str) -> bool:
        if prompt_id is None or self._probe_k <= 0:
            return False
        seen = self._prompt_seen_samples[prompt_id]
        if sample_key in seen:
            return len(seen) <= self._probe_k
        if len(seen) < self._probe_k:
            seen.add(sample_key)
            return True
        return False

    def _live_generated_tokens(self, attempt_id: str, now: float) -> float | None:
        if (now - self._live_snapshot_ts) > _LIVE_LOAD_TTL_S:
            return None
        val = self._live_output_tokens.get(attempt_id)
        return float(val) if val is not None else None

    def _estimate_prompt_tokens(self, prompt_id: str | None, now: float) -> float:
        if prompt_id is None:
            return self._default_est_tokens
        history = self._prompt_completed_tokens.get(prompt_id)
        if history:
            return sum(history) / len(history)
        est = self._default_est_tokens
        for task in self._active.values():
            if task.prompt_id != prompt_id:
                continue
            live_gen = self._live_generated_tokens(task.attempt_id, now)
            generated = (
                live_gen
                if live_gen is not None
                else max(0.0, now - task.start_ts) * self._est_decode_tps
            )
            prior = (
                float(self._session_tokens.get(task.session_id, 0))
                if task.session_id is not None
                else 0.0
            )
            est = max(est, prior + 1.5 * generated)
        return est

    def _worker_estimated_remaining_tokens(self, worker_idx: int, now: float) -> float:
        total = 0.0
        for task in self._active.values():
            if task.worker_idx != worker_idx:
                continue
            est_total = self._estimate_prompt_tokens(task.prompt_id, now)
            live_gen = self._live_generated_tokens(task.attempt_id, now)
            generated = (
                live_gen
                if live_gen is not None
                else max(0.0, now - task.start_ts) * self._est_decode_tps
            )
            prior = (
                float(self._session_tokens.get(task.session_id, 0))
                if task.session_id is not None
                else 0.0
            )
            remaining = max(64.0, est_total - (prior + generated))
            total += remaining
        return total

    def _observe_completion(self, completion_tokens: int, elapsed_s: float) -> None:
        if completion_tokens <= 0:
            return
        obs_tokens = float(completion_tokens)
        self._default_est_tokens = max(
            1.0,
            (1.0 - _EMA_ALPHA) * self._default_est_tokens + _EMA_ALPHA * obs_tokens,
        )
        self._ema_token_samples += 1
        if completion_tokens >= _EMA_TPS_MIN_TOKENS and elapsed_s >= 0.05:
            obs_tps = min(
                _MAX_DECODE_TPS,
                max(_MIN_DECODE_TPS, obs_tokens / elapsed_s),
            )
            self._est_decode_tps = (
                (1.0 - _EMA_ALPHA) * self._est_decode_tps + _EMA_ALPHA * obs_tps
            )
            self._ema_tps_samples += 1

    def _wake_next_pending(self) -> None:
        if self._paused:
            return
        cap = self._global_capacity()
        if cap <= 0:
            while self._pending:
                entry = self._pending.pop(0)
                if not entry.cancelled:
                    entry.admitted = True
                    self._reserved += 1
                    entry.event.set()
            return

        now = time.monotonic()
        while self._pending and (len(self._active) + self._reserved) < cap:
            self._pending = [e for e in self._pending if not e.cancelled]
            if not self._pending:
                break
            best_idx = min(
                range(len(self._pending)),
                key=lambda i: (
                    0 if self._pending[i].is_probe else 1,
                    -self._estimate_prompt_tokens(self._pending[i].prompt_id, now),
                    self._pending[i].seq,
                ),
            )
            entry = self._pending.pop(best_idx)
            entry.admitted = True
            self._reserved += 1
            if not entry.is_probe:
                self._lpt_dispatches += 1
            entry.event.set()

    async def _admit(
        self,
        logical_rid: str,
        prompt_id: str | None,
        session_id: str | None,
        sample_key: str,
    ) -> bool:
        while self._paused:
            await self._get_resume_event().wait()

        if self._is_continuation(logical_rid, session_id):
            return False

        is_probe = self._register_probe(prompt_id, sample_key)
        cap = self._global_capacity()
        if cap <= 0 or (len(self._active) + self._reserved) < cap:
            self._reserved += 1
            return True

        self._queued_waits += 1
        self._pending_seq += 1
        entry = _PendingEntry(
            seq=self._pending_seq,
            prompt_id=prompt_id,
            is_probe=is_probe,
            event=asyncio.Event(),
        )
        self._pending.append(entry)
        try:
            await entry.event.wait()
        except asyncio.CancelledError:
            entry.cancelled = True
            if entry in self._pending:
                self._pending.remove(entry)
            if entry.admitted:
                self._reserved = max(0, self._reserved - 1)
                self._wake_next_pending()
            raise
        return True

    def _select_worker(
        self,
        logical_rid: str,
        prompt_id: str | None,
        session_id: str | None,
        now: float,
    ) -> int:
        if logical_rid in self._preferred_workers:
            return self._preferred_workers.pop(logical_rid)
        if logical_rid in self._logical_workers:
            return self._logical_workers[logical_rid]
        if session_id is not None and session_id in self._session_workers:
            return self._session_workers[session_id]

        n = len(self._addrs)
        candidates = [
            i
            for i in range(n)
            if self._max_running_per_worker <= 0
            or self._inflight[i] < self._max_running_per_worker
        ]
        if not candidates:
            candidates = list(range(n))

        snapshot_fresh = (now - self._live_snapshot_ts) <= _LIVE_LOAD_TTL_S
        best = min(
            candidates,
            key=lambda w: (
                1
                if (snapshot_fresh and self._worker_kv_usage[w] >= _KV_HIGH_WATERMARK)
                else 0,
                self._worker_prompt_counts[w][prompt_id] if prompt_id else 0,
                self._worker_estimated_remaining_tokens(w, now),
                self._inflight[w],
                (w - self._cursor) % n,
            ),
        )
        self._cursor = (best + 1) % n
        return best

    async def acquire(
        self,
        *,
        attempt_id: str,
        logical_rid: str,
        prompt_id: str | None = None,
        session_id: str | None = None,
        sample_idx: int | None = None,
        preferred_rank: int | None = None,
        rebalanceable: bool = True,
    ) -> tuple[int, str]:
        """Admit a generation attempt and return ``(worker_idx, server_addr)``."""
        sample_key = (
            session_id
            if session_id is not None
            else (f"{prompt_id}:{sample_idx}" if sample_idx is not None else logical_rid)
        )
        used_reservation = await self._admit(
            logical_rid=logical_rid,
            prompt_id=prompt_id,
            session_id=session_id,
            sample_key=sample_key,
        )
        now = time.monotonic()
        try:
            worker_idx = self._select_worker(logical_rid, prompt_id, session_id, now)
        finally:
            if used_reservation:
                self._reserved = max(0, self._reserved - 1)

        self._inflight[worker_idx] += 1
        self._logical_workers[logical_rid] = worker_idx
        if session_id is not None:
            self._session_workers[session_id] = worker_idx
            if prompt_id is not None:
                self._session_prompt[session_id] = prompt_id
        if prompt_id is not None:
            self._worker_prompt_counts[worker_idx][prompt_id] += 1

        self._active[attempt_id] = _ActiveTask(
            attempt_id=attempt_id,
            logical_rid=logical_rid,
            worker_idx=worker_idx,
            prompt_id=prompt_id,
            session_id=session_id,
            start_ts=now,
            rebalanceable=rebalanceable,
        )
        self._total_dispatches += 1
        if preferred_rank is not None and worker_idx != preferred_rank:
            self._remote_dispatches += 1

        return worker_idx, self._addrs[worker_idx]

    def complete(
        self,
        *,
        attempt_id: str,
        completion_tokens: int = 0,
        aborted: bool = False,
        final: bool = True,
    ) -> None:
        """Record completion of a generation attempt and release its slot."""
        task = self._active.pop(attempt_id, None)
        if task is None:
            return
        now = time.monotonic()
        elapsed_s = max(0.0, now - task.start_ts)
        self._inflight[task.worker_idx] = max(0, self._inflight[task.worker_idx] - 1)
        if task.prompt_id is not None:
            counts = self._worker_prompt_counts[task.worker_idx]
            cur = counts.get(task.prompt_id, 0)
            if cur <= 1:
                counts.pop(task.prompt_id, None)
            else:
                counts[task.prompt_id] = cur - 1

        tokens = max(0, int(completion_tokens))
        if tokens > 0:
            self._worker_completed_tokens[task.worker_idx] += tokens
            self._observe_completion(tokens, elapsed_s)
            if task.session_id is not None:
                self._session_tokens[task.session_id] += tokens
            elif task.prompt_id is not None and not aborted:
                self._prompt_completed_tokens[task.prompt_id].append(float(tokens))

        if final and not aborted:
            self._logical_workers.pop(task.logical_rid, None)
            self._preferred_workers.pop(task.logical_rid, None)
            self._rebalance_counts.pop(task.logical_rid, None)

        self._wake_next_pending()
        self._maybe_log_metrics(now)

    def release_session(self, session_id: str) -> None:
        """Flush multi-turn session token totals and clear session stickiness."""
        self._session_workers.pop(session_id, None)
        prompt_id = self._session_prompt.pop(session_id, None)
        total_tokens = self._session_tokens.pop(session_id, 0)
        if prompt_id is not None and total_tokens > 0:
            self._prompt_completed_tokens[prompt_id].append(float(total_tokens))

    async def refresh_worker_loads(self) -> None:
        """Poll live per-request output tokens and KV usage from vLLM servers."""
        fetcher = self._load_fetcher or self._default_fetch_load
        coros = [
            asyncio.wait_for(fetcher(addr), timeout=_LIVE_LOAD_TIMEOUT_S)
            for addr in self._addrs
        ]
        results = await asyncio.gather(*coros, return_exceptions=True)
        merged_tokens: dict[str, int] = {}
        updated = False
        for idx, res in enumerate(results):
            if not isinstance(res, dict) or not res:
                continue
            updated = True
            kv = res.get("kv_cache_usage")
            if isinstance(kv, (int, float)):
                self._worker_kv_usage[idx] = max(0.0, min(1.0, float(kv)))
            rot = res.get("running_output_tokens")
            if isinstance(rot, dict):
                for raw_rid, tok in rot.items():
                    if isinstance(tok, int) and tok >= 0:
                        rid = _normalize_vllm_req_id(str(raw_rid))
                        merged_tokens[rid] = max(merged_tokens.get(rid, 0), tok)
                        merged_tokens[str(raw_rid)] = max(
                            merged_tokens.get(str(raw_rid), 0), tok
                        )
        if updated:
            self._live_output_tokens = merged_tokens
            self._live_snapshot_ts = time.monotonic()

    async def rebalance_once(self) -> bool:
        """Optionally abort one interruptible task on the busiest DP to rebalance."""
        if self._paused or len(self._addrs) < 2:
            return False
        await self.refresh_worker_loads()
        now = time.monotonic()
        rem = [
            self._worker_estimated_remaining_tokens(i, now)
            for i in range(len(self._addrs))
        ]
        busiest = max(range(len(self._addrs)), key=lambda i: rem[i])
        lightest = min(range(len(self._addrs)), key=lambda i: rem[i])
        if busiest == lightest:
            return False
        if (rem[busiest] - rem[lightest]) < self._rebalance_min_token_diff:
            return False
        if self._inflight[busiest] <= self._inflight[lightest]:
            return False

        eligible = [
            t
            for t in self._active.values()
            if t.worker_idx == busiest
            and t.rebalanceable
            and (now - t.start_ts) >= _REBALANCE_MIN_RUNTIME_S
            and self._rebalance_counts[t.logical_rid] < _MAX_REBALANCES_PER_REQUEST
        ]
        if not eligible:
            return False
        # Pick the most recently started eligible task to minimize wasted decode work
        victim = max(eligible, key=lambda t: t.start_ts)
        self._rebalance_counts[victim.logical_rid] += 1
        self._preferred_workers[victim.logical_rid] = lightest
        if victim.session_id is not None:
            self._session_workers[victim.session_id] = lightest
        self._total_rebalances += 1

        abort_fn = self._abort_fn or self._default_abort_request
        try:
            await asyncio.wait_for(
                abort_fn(self._addrs[busiest], victim.attempt_id),
                timeout=_LIVE_LOAD_TIMEOUT_S,
            )
        except Exception as exc:
            logger.debug(
                "SEER rebalance abort(%s, %s) ignored error: %s",
                self._addrs[busiest],
                victim.attempt_id,
                exc,
            )
        return True

    async def _monitor_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(_MONITOR_INTERVAL_S)
            if self._paused or not self._active:
                continue
            try:
                await self.rebalance_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("SEER monitor tick failed: %s", exc)

    def get_stats(self) -> dict[str, Any]:
        tot_tok = sum(self._worker_completed_tokens)
        mean_tok = tot_tok / len(self._addrs) if self._addrs else 0.0
        tok_skew = (
            (max(self._worker_completed_tokens) / mean_tok) if mean_tok > 0 else 1.0
        )
        remote_ratio = (
            self._remote_dispatches / self._total_dispatches
            if self._total_dispatches > 0
            else 0.0
        )
        return {
            "inflight": list(self._inflight),
            "pending": len(self._pending),
            "worker_tokens": list(self._worker_completed_tokens),
            "tok_skew": round(tok_skew, 4),
            "remote_ratio": round(remote_ratio, 4),
            "queued_waits": self._queued_waits,
            "lpt_dispatches": self._lpt_dispatches,
            "rebalances": self._total_rebalances,
            "default_est_tokens": round(self._default_est_tokens, 1),
            "est_decode_tps": round(self._est_decode_tps, 2),
            "worker_kv_usage": [round(x, 3) for x in self._worker_kv_usage],
        }

    def _maybe_log_metrics(self, now: float) -> None:
        if (now - self._last_metrics_log_ts) < _METRICS_LOG_INTERVAL_S:
            return
        self._last_metrics_log_ts = now
        s = self.get_stats()
        logger.info(
            "SEER stats inflight=%s pending=%d worker_tokens=%s tok_skew=%.3f "
            "remote_ratio=%.3f queued_waits=%d lpt_dispatches=%d rebalances=%d "
            "kv=%s",
            s["inflight"],
            s["pending"],
            s["worker_tokens"],
            s["tok_skew"],
            s["remote_ratio"],
            s["queued_waits"],
            s["lpt_dispatches"],
            s["rebalances"],
            s["worker_kv_usage"],
        )

    @staticmethod
    async def _default_fetch_load(addr: str) -> dict[str, Any] | None:
        import aiohttp

        base = addr if addr.startswith("http") else f"http://{addr}"
        timeout = aiohttp.ClientTimeout(total=_LIVE_LOAD_TIMEOUT_S)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                async with session.get(f"{base}/areal_scheduler_load") as resp:
                    if resp.status == 200:
                        data = await resp.json()
                        if isinstance(data, dict):
                            return data
            except Exception:
                pass
            # Fallback: read KV cache usage from Prometheus /metrics
            try:
                async with session.get(f"{base}/metrics") as resp:
                    if resp.status == 200:
                        text = await resp.text()
                        match = _PROM_KV_RE.search(text)
                        if match:
                            return {"kv_cache_usage": float(match.group(1))}
            except Exception:
                pass
        return None

    @staticmethod
    async def _default_abort_request(addr: str, attempt_id: str) -> None:
        import aiohttp

        base = addr if addr.startswith("http") else f"http://{addr}"
        timeout = aiohttp.ClientTimeout(total=_LIVE_LOAD_TIMEOUT_S)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{base}/areal_abort_request/{attempt_id}"):
                pass


def build_seer_router_app(router: SeerRouter):
    """Build a lightweight FastAPI control-plane app wrapping ``SeerRouter``."""
    global FastAPI, Request
    if FastAPI is None or Request is None:
        from fastapi import FastAPI as _FastAPI
        from fastapi import Request as _Request

        FastAPI = _FastAPI
        Request = _Request

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        router.start_monitor()
        try:
            yield
        finally:
            await router.stop_monitor()

    app = FastAPI(title="AReaL SEER Router", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/seer/stats")
    async def stats():
        return router.get_stats()

    @app.post("/seer/acquire")
    async def acquire(request: Request):
        body = await request.json()
        worker_idx, server_addr = await router.acquire(
            attempt_id=str(body["attempt_id"]),
            logical_rid=str(body["logical_rid"]),
            prompt_id=body.get("prompt_id"),
            session_id=body.get("session_id"),
            sample_idx=body.get("sample_idx"),
            preferred_rank=body.get("preferred_rank"),
            rebalanceable=bool(body.get("rebalanceable", True)),
        )
        return {"worker_idx": worker_idx, "server_addr": server_addr}

    @app.post("/seer/complete")
    async def complete(request: Request):
        body = await request.json()
        router.complete(
            attempt_id=str(body["attempt_id"]),
            completion_tokens=int(body.get("completion_tokens", 0)),
            aborted=bool(body.get("aborted", False)),
            final=bool(body.get("final", True)),
        )
        return {"status": "ok"}

    @app.post("/seer/release_session")
    async def release_session(request: Request):
        body = await request.json()
        router.release_session(str(body["session_id"]))
        return {"status": "ok"}

    @app.post("/seer/pause")
    async def pause():
        router.pause()
        return {"status": "ok"}

    @app.post("/seer/resume")
    async def resume():
        router.resume()
        return {"status": "ok"}

    return app


class SeerRouterServer:
    """Background-thread uvicorn server hosting ``SeerRouter`` inside RolloutController."""

    def __init__(self, router: SeerRouter, host: str, port: int) -> None:
        self.router = router
        self.host = host
        self.port = port
        self._server: Any = None
        self._thread: threading.Thread | None = None

    @property
    def addr(self) -> str:
        from areal.utils.network import format_hostport

        return format_hostport(self.host, self.port)

    def start(self, startup_timeout: float = 15.0) -> str:
        import urllib.request

        import uvicorn

        app = build_seer_router_app(self.router)
        config = uvicorn.Config(
            app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)

        def _run() -> None:
            self._server.run()

        self._thread = threading.Thread(
            target=_run, name="seer-router-server", daemon=True
        )
        self._thread.start()

        deadline = time.monotonic() + startup_timeout
        health_url = f"http://{self.addr}/health"
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return self.addr
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"SEER router server failed to start on {self.addr}")

    def pause(self) -> None:
        self._post_control("/seer/pause")

    def resume(self) -> None:
        self._post_control("/seer/resume")

    def _post_control(self, endpoint: str) -> None:
        import urllib.request

        req = urllib.request.Request(
            f"http://{self.addr}{endpoint}", data=b"{}", method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0):
                pass
        except Exception as exc:
            logger.debug("SEER control %s ignored error: %s", endpoint, exc)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self._server = None
        self._thread = None


class SeerRouterClient:
    """Async control-plane client used by RemoteInfEngine workers."""

    def __init__(self, router_addr: str) -> None:
        self.router_addr = router_addr

    async def acquire(
        self,
        *,
        attempt_id: str,
        logical_rid: str,
        prompt_id: str | None = None,
        session_id: str | None = None,
        sample_idx: int | None = None,
        preferred_rank: int | None = None,
        rebalanceable: bool = True,
        session: Any = None,
        timeout: float = 3600.0,
    ) -> tuple[int, str]:
        from areal.infra.utils.http import arequest_with_retry

        res = await arequest_with_retry(
            session=session,
            addr=self.router_addr,
            endpoint="/seer/acquire",
            payload={
                "attempt_id": attempt_id,
                "logical_rid": logical_rid,
                "prompt_id": prompt_id,
                "session_id": session_id,
                "sample_idx": sample_idx,
                "preferred_rank": preferred_rank,
                "rebalanceable": rebalanceable,
            },
            method="POST",
            max_retries=3,
            timeout=timeout,
        )
        assert isinstance(res, dict)
        return int(res["worker_idx"]), str(res["server_addr"])

    async def complete(
        self,
        *,
        attempt_id: str,
        completion_tokens: int = 0,
        aborted: bool = False,
        final: bool = True,
        session: Any = None,
    ) -> None:
        from areal.infra.utils.http import arequest_with_retry

        try:
            await arequest_with_retry(
                session=session,
                addr=self.router_addr,
                endpoint="/seer/complete",
                payload={
                    "attempt_id": attempt_id,
                    "completion_tokens": completion_tokens,
                    "aborted": aborted,
                    "final": final,
                },
                method="POST",
                max_retries=3,
                timeout=30.0,
            )
        except Exception as exc:
            logger.debug("SEER complete(%s) ignored error: %s", attempt_id, exc)

    async def release_session(self, session_id: str, session: Any = None) -> None:
        from areal.infra.utils.http import arequest_with_retry

        try:
            await arequest_with_retry(
                session=session,
                addr=self.router_addr,
                endpoint="/seer/release_session",
                payload={"session_id": session_id},
                method="POST",
                max_retries=2,
                timeout=10.0,
            )
        except Exception as exc:
            logger.debug("SEER release_session(%s) ignored error: %s", session_id, exc)
