# SPDX-License-Identifier: Apache-2.0
"""RollPacker tail-batching scheduler, selection, cancellation, and packed workflow."""

from areal.rollpacker.cancellation import (
    REQUEST_HEADER,
    ROLLPACKER_TIMEOUT_S,
    SCOPE_HEADER,
    RollPackerScopeClosed,
    ScopeCancellationMiddleware,
    ScopeCancellationRegistry,
    rollpacker_scope,
    wait_for_control,
)
from areal.rollpacker.selection import (
    FirstN,
    collect_first,
    collect_first_and_cancel,
    require_version,
)
from areal.rollpacker.stream import Prompt, PromptLoader, PromptStream, Round

__all__ = [
    "FirstN",
    "Prompt",
    "PromptLoader",
    "PromptStream",
    "REQUEST_HEADER",
    "ROLLPACKER_TIMEOUT_S",
    "RollPackerScopeClosed",
    "Round",
    "SCOPE_HEADER",
    "ScopeCancellationMiddleware",
    "ScopeCancellationRegistry",
    "collect_first",
    "collect_first_and_cancel",
    "require_version",
    "rollpacker_scope",
    "wait_for_control",
]
