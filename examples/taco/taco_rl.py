# SPDX-License-Identifier: Apache-2.0
"""TACO-verified multi-turn coding RL training entrypoint for AReaL."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.utils.hf_utils import load_hf_tokenizer


def load_taco_jsonl_dataset(
    path: str,
    tokenizer: Any = None,
    max_length: int | None = None,
):
    """Load a local JSONL TACO-verified dataset with id/query/input_output fields."""
    from datasets import load_dataset

    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"TACO dataset not found: {path}")
    if data_path.is_dir():
        files = sorted(str(p) for p in data_path.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No .jsonl files found in {path}")
        ds = load_dataset("json", data_files=files, split="train")
    else:
        ds = load_dataset("json", data_files=str(data_path), split="train")

    if max_length is not None and tokenizer is not None:

        def _within_max_len(sample: dict[str, Any]) -> bool:
            text = str(
                sample.get("query") or sample.get("question") or sample.get("prompt") or ""
            )
            return len(tokenizer.encode(text, add_special_tokens=False)) <= max_length

        ds = ds.filter(_within_max_len)
    return ds


def main(args: list[str] | None = None) -> None:
    config, _ = load_expr_config(args if args is not None else sys.argv[1:], GRPOConfig)
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    train_dataset = load_taco_jsonl_dataset(
        path=config.train_dataset.path,
        tokenizer=tokenizer,
        max_length=config.train_dataset.max_length,
    )

    workflow_kwargs = dict(
        temperature=config.gconfig.temperature,
        top_p=config.gconfig.top_p,
        max_completion_tokens=config.gconfig.max_new_tokens,
        max_turns=int(os.getenv("TACO_MAX_TURNS", "6")),
        tool_timeout_s=float(os.getenv("TACO_TOOL_TIMEOUT_S", "3.0")),
        case_timeout_s=float(os.getenv("TACO_CASE_TIMEOUT_S", "2.0")),
        grade_timeout_s=float(os.getenv("TACO_GRADE_TIMEOUT_S", "20.0")),
        max_cases=int(os.getenv("TACO_MAX_TEST_CASES", "16")),
    )

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=None,
    ) as trainer:
        trainer.train(
            workflow="examples.taco.taco_agent.TacoAgent",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=None,
        )


if __name__ == "__main__":
    main()
