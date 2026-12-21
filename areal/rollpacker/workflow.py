# SPDX-License-Identifier: Apache-2.0
"""Sample-level speculative racing workflow wrapper for RollPacker."""

from __future__ import annotations

import asyncio
import math
from logging import Logger
from typing import Any

from areal.api import InferenceEngine, RolloutWorkflow
from areal.rollpacker.cancellation import (
    ROLLPACKER_TIMEOUT_S,
    RollPackerScopeClosed,
    rollpacker_scope,
)
from areal.rollpacker.selection import collect_first_and_cancel, require_version
from areal.utils.data import concat_padded_tensors


def _validate_sample(traj: dict[str, Any] | None, expected_version: int | None) -> bool:
    """Check that a single-sample trajectory is valid, finite, and version-exact."""
    if traj is None or not isinstance(traj, dict):
        return False
    rewards = traj.get("rewards")
    if rewards is not None:
        if hasattr(rewards, "numel"):
            if rewards.numel() == 0:
                return False
            vals = rewards.detach().float().reshape(-1).tolist()
            if any(not math.isfinite(v) for v in vals):
                return False
        elif isinstance(rewards, (int, float)) and not math.isfinite(rewards):
            return False

    loss_mask = traj.get("loss_mask")
    if loss_mask is not None and hasattr(loss_mask, "sum"):
        if float(loss_mask.sum().item()) <= 0.0:
            return False

    if expected_version is not None:
        versions = traj.get("versions")
        if versions is not None and hasattr(versions, "reshape"):
            flat = versions.detach().reshape(-1).tolist()
            # Prompt tokens have version == -1; generated tokens must match expected_version
            gen_versions = [int(v) for v in flat if int(v) >= 0]
            if gen_versions:
                require_version(expected_version, gen_versions)
    return True


class PackedGroupedRolloutWorkflow(RolloutWorkflow):
    """Run ``group_size + extra_samples`` siblings, keep first ``group_size`` valid."""

    def __init__(
        self,
        workflow: RolloutWorkflow,
        group_size: int,
        logger: Logger,
        *,
        extra_samples: int = 0,
        expected_version: int | None = None,
        cleanup_timeout: float = ROLLPACKER_TIMEOUT_S,
        scope: str | None = None,
    ):
        if group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {group_size}")
        if extra_samples < 0:
            raise ValueError(f"extra_samples must be >= 0, got {extra_samples}")
        self.workflow = workflow
        self.group_size = group_size
        self.extra_samples = extra_samples
        self.expected_version = expected_version
        self.cleanup_timeout = cleanup_timeout
        self.scope = scope
        self.logger = logger

    async def arun_episode(
        self, engine: InferenceEngine, data: dict[str, Any]
    ) -> dict[str, Any] | None:
        token = (
            rollpacker_scope.set(self.scope) if self.scope is not None else None
        )
        try:
            candidates = self.group_size + self.extra_samples

            async def _run_slot(_slot: int) -> dict[str, Any] | None:
                res = await self.workflow.arun_episode(engine, data)
                if not _validate_sample(res, self.expected_version):
                    return None
                return res

            try:
                selected = await collect_first_and_cancel(
                    range(candidates),
                    self.group_size,
                    _run_slot,
                    cleanup_timeout=self.cleanup_timeout,
                    require_full=True,
                )
            except (asyncio.CancelledError, RollPackerScopeClosed):
                raise
            except RuntimeError as exc:
                self.logger.warning("PackedGroupedRolloutWorkflow incomplete: %s", exc)
                return None

            valid_results = list(selected.values())
            concatenated = concat_padded_tensors(valid_results)
            return concatenated if concatenated else None
        finally:
            if token is not None:
                rollpacker_scope.reset(token)
