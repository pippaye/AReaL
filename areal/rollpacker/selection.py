# SPDX-License-Identifier: Apache-2.0
"""Selection and early-cancellation primitives for RollPacker."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Generic, TypeVar

T = TypeVar("T")


class FirstN(Generic[T]):
    """Admit the first eligible completions, return them in input order."""

    def __init__(self, target: int):
        if target <= 0:
            raise ValueError("RollPacker selection target must be positive")
        self.target = target
        self._seen: set[int] = set()
        self._selected: dict[int, T] = {}

    def observe(self, ordinal: int, result: T | None) -> bool:
        if ordinal in self._seen:
            raise ValueError(f"Duplicate RollPacker result: {ordinal}")
        self._seen.add(ordinal)
        if result is None or len(self._selected) == self.target:
            return False
        self._selected[ordinal] = result
        return True

    def selected(self, *, require_full: bool = False) -> dict[int, T]:
        if require_full and len(self._selected) != self.target:
            raise RuntimeError(
                "RollPacker did not obtain a complete batch; no actor update"
            )
        return dict(sorted(self._selected.items()))


def require_version(expected: int, versions: Iterable[int]) -> None:
    if any(version != expected for version in versions):
        raise RuntimeError("RollPacker sample has an unexpected policy version")


async def collect_first(
    ordinals: Sequence[int],
    target: int,
    run: Callable[[int], Awaitable[T | None]],
) -> dict[int, T]:
    """Race candidates while retaining ownership until all children finish."""
    selection = FirstN[T](target)

    async def run_one(ordinal: int):
        return ordinal, await run(ordinal)

    jobs = [asyncio.create_task(run_one(ordinal)) for ordinal in ordinals]
    try:
        for completed in asyncio.as_completed(jobs):
            ordinal, result = await completed
            selection.observe(ordinal, result)
    finally:
        await asyncio.gather(*jobs, return_exceptions=True)
    return selection.selected()


async def collect_first_and_cancel(
    ordinals: Sequence[int],
    target: int,
    run: Callable[[int], Awaitable[T | None]],
    *,
    cleanup_timeout: float,
    require_full: bool = True,
) -> dict[int, T]:
    """Opt-in race: a selected group is not publishable until every loser exits."""
    selection = FirstN[T](target)

    async def one(slot: int):
        return slot, await run(slot)

    jobs = [asyncio.create_task(one(slot)) for slot in ordinals]
    try:
        admitted = 0
        for future in asyncio.as_completed(jobs):
            slot, value = await future
            admitted += selection.observe(slot, value)
            if admitted == target:
                break
    finally:
        for job in jobs:
            if not job.done():
                job.cancel()

        async def join():
            if not jobs:
                return
            done, pending = await asyncio.wait(jobs, timeout=cleanup_timeout)
            for job in pending:
                job.add_done_callback(
                    lambda t: None if t.cancelled() else t.exception()
                )
            errors = [
                t.exception()
                for t in done
                if not t.cancelled() and t.exception() is not None
            ]
            if errors:
                raise errors[0]
            if pending:
                raise TimeoutError("RollPacker candidate cleanup not confirmed")

        cleanup = asyncio.create_task(join())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await asyncio.shield(cleanup)
            raise
    return selection.selected(require_full=require_full)
