# SPDX-License-Identifier: Apache-2.0
"""Local JSONL math RLVR training entrypoint (e.g. ORZ-Math) for AReaL."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.utils import logging
from areal.utils.hf_utils import apply_chat_template, load_hf_tokenizer

logger = logging.getLogger("MathJsonlRL")


def extract_prompt_payload(data: dict[str, Any]) -> Any:
    """Extract either chat messages or a pre-formatted raw prompt string."""
    messages = data.get("messages")
    if isinstance(messages, list) and messages:
        return messages
    prompt = data.get("prompt")
    if prompt is not None and prompt != "":
        return prompt
    for key in ("query", "question"):
        val = data.get(key)
        if val is not None and str(val).strip():
            return [{"role": "user", "content": str(val)}]
    raise KeyError(
        f"Math JSONL row missing prompt/messages/query/question keys: {sorted(data.keys())}"
    )


def build_input_ids(
    prompt_payload: Any,
    tokenizer: Any,
    enable_thinking: bool,
) -> list[int]:
    """Tokenize either a pre-formatted prompt string or a list of chat messages."""
    if isinstance(prompt_payload, str):
        return list(tokenizer.encode(prompt_payload, add_special_tokens=False))
    return list(
        apply_chat_template(
            tokenizer,
            prompt_payload,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    )


def _strip_cot_prefix(text: str) -> str:
    """Drop chain-of-thought prefixes before math answer extraction."""
    if not isinstance(text, str):
        return ""
    think_match = re.search(r"</think>(.*)$", text, re.DOTALL)
    if think_match and think_match.group(1).strip():
        return think_match.group(1)
    answer_match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    if answer_match:
        return answer_match.group(1)
    return text


def _extract_last_boxed(text: str) -> str | None:
    """Extract the last ``\\boxed{...}`` expression (fallback when math_verify is absent)."""
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        return None
    return text[start : pos - 1].strip()


def _normalize_ground_truths(
    solutions: Any = None,
    answer: Any = None,
) -> list[str]:
    """Collect non-empty string ground-truth answers from solutions/answer fields."""
    candidates: list[str] = []
    for raw in (solutions, answer):
        if raw is None:
            continue
        if isinstance(raw, (list, tuple)):
            for item in raw:
                text = str(item).strip()
                if text:
                    candidates.append(text)
        else:
            text = str(raw).strip()
            if text:
                candidates.append(text)
    return candidates


def _verify_single(completion: str, ground_truth: str) -> float:
    try:
        from areal.reward import get_math_verify_worker

        worker = get_math_verify_worker()
        return float(worker.verify(completion, ground_truth))
    except ImportError:
        # Offline fallback for minimal environments without math_verify installed.
        pred = _extract_last_boxed(completion)
        gold = _extract_last_boxed(ground_truth) or ground_truth.strip()
        if pred is None:
            nums = re.findall(r"-?\d+(?:\.\d+)?", completion)
            pred = nums[-1] if nums else ""
        return 1.0 if pred.strip() == gold.strip() and pred.strip() != "" else 0.0


def math_jsonl_reward_fn(
    prompt: str,
    completions: str,
    prompt_ids: list[int],
    completion_ids: list[int],
    /,
    *,
    solutions: Any = None,
    answer: Any = None,
    **kwargs: Any,
) -> float:
    """Score math completion against one or more ground-truth solutions.

    The first four arguments are positional-only so ``**task_data`` from
    datasets with a ``"prompt"`` column (such as ORZ-Math) does not collide
    with the positional ``prompt`` parameter.
    """
    del prompt, prompt_ids, completion_ids, kwargs
    gts = _normalize_ground_truths(solutions=solutions, answer=answer)
    if not gts:
        return 0.0
    comp_str = _strip_cot_prefix(str(completions))
    best = 0.0
    for gt in gts:
        try:
            score = _verify_single(comp_str, gt)
        except Exception:
            logger.warning("Exception in math_jsonl_reward_fn", exc_info=True)
            score = 0.0
        if score >= 1.0:
            return 1.0
        if score > best:
            best = score
    return best


def _iter_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No .jsonl files found in {path}")
    rows: list[dict[str, Any]] = []
    for fp in files:
        with fp.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                rows.append(json.loads(stripped))
    return rows


def load_math_jsonl_dataset(
    path: str,
    tokenizer: Any = None,
    max_length: int | None = None,
    enable_thinking: bool = False,
):
    """Load a local math JSONL dataset and filter prompts exceeding ``max_length``."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Math dataset not found: {path}")

    rows = _iter_jsonl_rows(data_path)
    if max_length is not None and tokenizer is not None:
        filtered: list[dict[str, Any]] = []
        for row in rows:
            payload = extract_prompt_payload(row)
            if isinstance(payload, str) and len(payload) <= max_length:
                filtered.append(row)
                continue
            token_ids = build_input_ids(payload, tokenizer, enable_thinking)
            if len(token_ids) <= max_length:
                filtered.append(row)
        rows = filtered

    try:
        from datasets import Dataset

        return Dataset.from_list(rows)
    except ImportError:
        return rows


def main(args: list[str] | None = None) -> None:
    config, _ = load_expr_config(
        args if args is not None else sys.argv[1:], GRPOConfig
    )
    tokenizer = load_hf_tokenizer(config.tokenizer_path)

    train_dataset = load_math_jsonl_dataset(
        path=config.train_dataset.path,
        tokenizer=tokenizer,
        max_length=config.train_dataset.max_length,
        enable_thinking=False,
    )

    workflow_kwargs = dict(
        reward_fn="examples.math.math_jsonl_rl.math_jsonl_reward_fn",
        gconfig=config.gconfig,
        tokenizer=config.tokenizer_path,
        enable_thinking=False,
        get_input_ids_fn="examples.math.math_jsonl_rl.build_input_ids",
        data_extract_prompt_fn="examples.math.math_jsonl_rl.extract_prompt_payload",
    )

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=None,
    ) as trainer:
        trainer.train(
            workflow="areal.workflow.rlvr.RLVRWorkflow",
            workflow_kwargs=workflow_kwargs,
            eval_workflow=None,
        )


if __name__ == "__main__":
    main()
