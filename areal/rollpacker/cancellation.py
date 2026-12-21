# SPDX-License-Identifier: Apache-2.0
"""Scoped task admission and cancellation shared by vLLM rollout layers."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

rollpacker_scope: ContextVar[str | None] = ContextVar(
    "areal_rollpacker_scope", default=None
)
ROLLPACKER_TIMEOUT_S = 30.0
SCOPE_HEADER = "x-areal-rollpacker-scope"
REQUEST_HEADER = "x-request-id"


class RollPackerScopeClosed(RuntimeError):
    pass


async def wait_for_control(operation: Awaitable[Any], timeout: float) -> Any:
    """Bound control RPCs without waiting indefinitely for a stuck cleanup."""
    task = asyncio.ensure_future(operation)

    def consume_result(done):
        if not done.cancelled():
            done.exception()

    try:
        done, _ = await asyncio.wait([task], timeout=max(0.0, timeout))
    except BaseException:
        task.cancel()
        task.add_done_callback(consume_result)
        raise
    if not done:
        task.cancel()
        task.add_done_callback(consume_result)
        raise TimeoutError("RollPacker control deadline expired")
    return task.result()


class ScopeCancellationRegistry:
    """Event-loop-local tasks and a bounded fence for monotonically issued scopes."""

    def __init__(self) -> None:
        self.closed_through: dict[str, int] = {}
        self.tasks: dict[asyncio.Task, str | None] = {}
        self.acks: dict[str, dict[str, Any]] = {}
        self.lock = asyncio.Lock()
        self.gate = asyncio.Event()
        self.gate.set()

    @staticmethod
    def _parts(scope: str) -> tuple[str, int]:
        namespace, sequence = scope.rsplit(":", 1)
        if not namespace or not sequence.isdecimal():
            raise ValueError(f"invalid RollPacker scope: {scope!r}")
        return namespace, int(sequence)

    def is_closed(self, scope: str) -> bool:
        namespace, sequence = self._parts(scope)
        return sequence <= self.closed_through.get(namespace, -1)

    def close(self, scope: str) -> dict[str, Any]:
        namespace, sequence = self._parts(scope)
        self.closed_through[namespace] = max(
            sequence, self.closed_through.get(namespace, -1)
        )
        return {"scope": scope, "closed": True}

    async def run(
        self, scope: str | None, operation: Callable[[], Awaitable[Any]]
    ) -> Any:
        if scope is not None and self.is_closed(scope):
            raise RollPackerScopeClosed(f"RollPacker scope is closed: {scope}")
        await self.gate.wait()
        if scope is not None and self.is_closed(scope):
            raise RollPackerScopeClosed(f"RollPacker scope is closed: {scope}")
        task = asyncio.current_task()
        assert task is not None
        self.tasks[task] = scope
        token = rollpacker_scope.set(scope)
        try:
            return await operation()
        finally:
            rollpacker_scope.reset(token)
            self.tasks.pop(task, None)

    async def cancel(
        self,
        scope: str,
        timeout: float,
        confirm: Callable[[], Awaitable[None]] | None = None,
        *,
        cancel_tasks: bool = True,
    ) -> dict[str, Any]:
        if timeout <= 0:
            raise TimeoutError(f"RollPacker cancellation deadline expired: {scope}")
        self.close(scope)

        async def operation():
            async with self.lock:
                namespace, _ = self._parts(scope)
                if self.acks.get(namespace, {}).get("scope") == scope:
                    return self.acks[namespace]
                selected = [
                    task for task, owner in self.tasks.items() if owner == scope
                ]
                if cancel_tasks:
                    for task in selected:
                        task.cancel()
                if selected:
                    await asyncio.wait(selected)
                    for task in selected:
                        if not task.cancelled() and task.exception() is not None:
                            raise RuntimeError(
                                f"RollPacker task cleanup failed: {scope}"
                            ) from task.exception()
                self.gate.clear()
                try:
                    if confirm is not None:
                        if any(owner != scope for owner in self.tasks.values()):
                            raise RuntimeError(
                                "RollPacker backend confirmation refused with foreign requests"
                            )
                        await confirm()
                finally:
                    self.gate.set()
                result = {
                    "scope": scope,
                    "quiesced": True,
                    "cancelled_tasks": len(selected),
                }
                self.acks[namespace] = result
                return result

        return await wait_for_control(operation(), timeout)


class ScopeCancellationMiddleware:
    """Fence every generation route before HTTP preprocessing begins."""

    def __init__(self, app, registry: ScopeCancellationRegistry, request_ids) -> None:
        self.app = app
        self.registry = registry
        self.request_ids = request_ids

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") not in {
            "/v1/completions",
            "/v1/chat/completions",
        }:
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", ())}
        value = headers.get(SCOPE_HEADER.encode())
        owner = value.decode("ascii") if value is not None else None
        started = False

        async def observed_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        async def operation():
            request_id = headers.get(REQUEST_HEADER.encode())
            if owner is not None:
                if not request_id:
                    raise ValueError("scoped generation requires X-Request-Id header")
                self.request_ids.setdefault(owner, set()).add(
                    request_id.decode("ascii")
                )
            await self.app(scope, receive, observed_send)

        try:
            await self.registry.run(owner, operation)
        except (RollPackerScopeClosed, asyncio.CancelledError):
            if owner is None or not self.registry.is_closed(owner):
                raise
            if not started:
                from starlette.responses import JSONResponse

                await JSONResponse(
                    {"error": "rollpacker scope cancelled", "scope": owner},
                    status_code=409,
                )(scope, receive, send)
