# SPDX-License-Identifier: Apache-2.0
"""Stateful prompt stream implementing RollPacker short/long rounds and recovery."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any, Protocol


class PromptLoader(Protocol):
    batch_size: int | None
    drop_last: bool
    sampler: Any

    def __len__(self) -> int: ...

    def __iter__(self) -> Iterator[list[dict[str, Any]]]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


@dataclass
class Prompt:
    ordinal: int
    data: dict[str, Any]


@dataclass
class Round:
    prompts: list[Prompt]
    n_deferred: int
    speculative: bool


class PromptStream:
    """Stateful loader adapter; checkpoint the FIFO and unread rows with the cursor."""

    _SCHEMA = 1

    def __init__(
        self,
        loader: PromptLoader,
        *,
        max_steps: int,
        extra_prompts: int,
        group_size: int,
        extra_samples: int,
    ) -> None:
        if not loader.batch_size or not len(loader) or not loader.drop_last:
            raise ValueError(
                "RollPacker requires full batches (train_dataset.drop_last=true)"
            )
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("RollPacker max_steps must be a positive integer")
        if type(group_size) is not int or group_size <= 0:
            raise ValueError("RollPacker group_size must be a positive integer")
        if any(type(n) is not int or n < 0 for n in (extra_prompts, extra_samples)):
            raise ValueError("RollPacker candidate counts must be nonnegative integers")
        self._loader = loader
        self.batch_size = loader.batch_size
        self.max_steps = max_steps
        self.extra_prompts = extra_prompts
        self.group_size = group_size
        self.extra_samples = extra_samples
        self.completed_steps = 0
        self._deferred: deque[Prompt] = deque()
        self._unread: deque[dict[str, Any]] = deque()
        self._iter: Iterator[list[dict[str, Any]]] | None = None
        self._loader_state: dict[str, Any] | None = None
        self._pending: Round | None = None

    def __len__(self) -> int:
        return len(self._loader)

    def _take(self) -> dict[str, Any]:
        if not self._unread:
            if self._iter is None:
                set_epoch = getattr(self._loader.sampler, "set_epoch", None)
                if set_epoch is not None:
                    set_epoch(self.completed_steps // len(self))
                self._iter = iter(self._loader)
                self._loader_state = None
            rows = next(self._iter, [])
            if len(rows) != self.batch_size:
                raise RuntimeError(
                    "RollPacker prompt stream exhausted before the planned step"
                )
            self._unread.extend(rows)
        return self._unread.popleft()

    def reserve(self) -> Round:
        if self._pending is not None:
            raise RuntimeError(
                "An unfinished RollPacker batch cannot be retried in place"
            )
        if self.completed_steps >= self.max_steps:
            raise RuntimeError("RollPacker prompt stream exhausted")
        size = self.batch_size
        offset = self.completed_steps % len(self)
        remaining_steps = min(len(self) - offset, self.max_steps - self.completed_steps)
        unseen = remaining_steps * size - len(self._deferred)
        if len(self._deferred) >= size:
            fresh, deferred, speculative = 0, size, False
        elif unseen >= size + self.extra_prompts:
            fresh, deferred, speculative = size + self.extra_prompts, 0, True
        else:
            deferred = len(self._deferred)
            fresh, speculative = size - deferred, False
        ordinal = self.completed_steps * size + len(self._deferred)
        prompts = [self._deferred[i] for i in range(deferred)]
        prompts.extend(Prompt(ordinal + i, self._take()) for i in range(fresh))
        self._pending = Round(prompts, deferred, speculative)
        return self._pending

    def commit(self, winners: set[int]) -> None:
        round_ = self._pending
        if (
            round_ is None
            or len(winners) != self.batch_size
            or not winners.issubset(p.ordinal for p in round_.prompts)
        ):
            raise ValueError(
                "RollPacker can only commit a complete batch from its reservation"
            )
        for _ in range(round_.n_deferred):
            self._deferred.popleft()
        self._deferred.extend(p for p in round_.prompts if p.ordinal not in winners)
        self.completed_steps += 1
        self._pending = None
        if (
            self.completed_steps % len(self) == 0
            or self.completed_steps == self.max_steps
        ):
            if self._deferred or self._unread:
                raise RuntimeError("RollPacker left prompts at the end of a scope")
            self._iter = None
            self._loader_state = None

    def _recipe(self) -> list[int]:
        return [
            len(self),
            self.batch_size,
            self.group_size,
            self.extra_prompts,
            self.extra_samples,
            self.max_steps,
        ]

    def state_dict(self) -> dict[str, Any]:
        if self._pending is not None:
            raise RuntimeError("Cannot checkpoint an unfinished RollPacker batch")
        return {
            "rollpacker_schema": self._SCHEMA,
            "recipe": self._recipe(),
            "completed_steps": self.completed_steps,
            "deferred": [asdict(prompt) for prompt in self._deferred],
            "unread": list(self._unread),
            "loader": self._loader.state_dict()
            if self._iter is not None
            else self._loader_state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            state.get("rollpacker_schema") != self._SCHEMA
            or state["recipe"] != self._recipe()
        ):
            raise ValueError(
                "RollPacker requires a recovery checkpoint with a matching batch recipe and scope"
            )
        completed = state["completed_steps"]
        deferred = [Prompt(**prompt) for prompt in state["deferred"]]
        unread = state["unread"]
        offset = completed % len(self)
        last_scope_step = min(self.max_steps, completed - offset + len(self))
        lower = (completed - offset) * self.batch_size
        upper = completed * self.batch_size + len(deferred)
        ordinals = {p.ordinal for p in deferred}
        if (
            not 0 <= completed <= self.max_steps
            or len(ordinals) != len(deferred)
            or len(unread) >= self.batch_size
            or any(not lower <= ordinal < upper for ordinal in ordinals)
            or upper > last_scope_step * self.batch_size
            or ((not offset or completed == self.max_steps) and (deferred or unread))
            or ((deferred or unread) and state["loader"] is None)
            or (len(deferred) + len(unread)) % self.batch_size
        ):
            raise ValueError("RollPacker checkpoint has an inconsistent prompt cursor")
        self.completed_steps = completed
        self._deferred = deque(deferred)
        self._unread = deque(unread)
        self._loader_state = state["loader"]
        self._iter = None
        self._pending = None
        if self._loader_state is not None:
            self._loader.load_state_dict(self._loader_state)
