# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for examples.math.math_jsonl_rl."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_math_jsonl_module():
    """Import examples.math.math_jsonl_rl even in minimal local test environments."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        from examples.math import math_jsonl_rl

        return math_jsonl_rl
    except ImportError:
        stub_names = (
            "areal",
            "areal.api",
            "areal.api.cli_args",
            "areal.utils",
            "areal.utils.logging",
            "areal.utils.hf_utils",
        )
        saved = {name: sys.modules.get(name) for name in stub_names}
        try:
            areal_pkg = types.ModuleType("areal")
            areal_pkg.__path__ = [str(ROOT / "areal")]
            areal_pkg.PPOTrainer = object
            sys.modules["areal"] = areal_pkg

            api_pkg = types.ModuleType("areal.api")
            cli_mod = types.ModuleType("areal.api.cli_args")
            cli_mod.GRPOConfig = object
            cli_mod.load_expr_config = lambda *a, **k: (None, None)
            sys.modules["areal.api"] = api_pkg
            sys.modules["areal.api.cli_args"] = cli_mod

            utils_pkg = types.ModuleType("areal.utils")
            utils_pkg.__path__ = [str(ROOT / "areal/utils")]
            log_mod = types.ModuleType("areal.utils.logging")
            log_mod.getLogger = logging.getLogger
            hf_mod = types.ModuleType("areal.utils.hf_utils")

            def _fake_apply_chat_template(tokenizer, messages, **_kwargs):
                joined = " ".join(m["content"] for m in messages)
                return tokenizer.encode(joined, add_special_tokens=False)

            hf_mod.apply_chat_template = _fake_apply_chat_template
            hf_mod.load_hf_tokenizer = lambda *a, **k: None
            utils_pkg.logging = log_mod
            utils_pkg.hf_utils = hf_mod
            sys.modules["areal.utils"] = utils_pkg
            sys.modules["areal.utils.logging"] = log_mod
            sys.modules["areal.utils.hf_utils"] = hf_mod

            spec = importlib.util.spec_from_file_location(
                "examples.math.math_jsonl_rl", ROOT / "examples/math/math_jsonl_rl.py"
            )
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules["examples.math.math_jsonl_rl"] = mod
            spec.loader.exec_module(mod)
            return mod
        finally:
            for name, orig in saved.items():
                if orig is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = orig


math_mod = _load_math_jsonl_module()


class _DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [ord(ch) for ch in text]


class TestMathJsonlRL(unittest.TestCase):
    def test_extract_prompt_payload_and_tokenize(self):
        tok = _DummyTokenizer()
        # Pre-formatted ORZ-Math raw string prompt
        orz_row = {
            "prompt": "User: Solve 1+1\nAssistant: <think>\n",
            "solutions": [r"\boxed{2}"],
            "query_id": "q1",
        }
        payload = math_mod.extract_prompt_payload(orz_row)
        self.assertIsInstance(payload, str)
        ids = math_mod.build_input_ids(payload, tok, enable_thinking=False)
        self.assertEqual(ids, [ord(c) for c in orz_row["prompt"]])

        # Generic chat messages / question format
        q_row = {"question": "What is 2+2?", "answer": "4"}
        q_payload = math_mod.extract_prompt_payload(q_row)
        self.assertEqual(q_payload, [{"role": "user", "content": "What is 2+2?"}])
        q_ids = math_mod.build_input_ids(q_payload, tok, enable_thinking=True)
        self.assertEqual(q_ids, [ord(c) for c in "What is 2+2?"])

    def test_reward_fn_scoring(self):
        self.assertEqual(
            math_mod.math_jsonl_reward_fn(
                "p", r"Therefore the answer is \boxed{994}.", [], [], solutions=[r"\boxed{994}"]
            ),
            1.0,
        )
        self.assertEqual(
            math_mod.math_jsonl_reward_fn(
                "p", r"Therefore the answer is \boxed{993}.", [], [], solutions=[r"\boxed{994}"]
            ),
            0.0,
        )
        self.assertEqual(
            math_mod.math_jsonl_reward_fn(
                "p", r"\boxed{42}", [], [], answer="42"
            ),
            1.0,
        )
        self.assertEqual(
            math_mod.math_jsonl_reward_fn("p", r"\boxed{42}", [], []),
            0.0,
        )
        # task_data containing "prompt" must not collide with positional prompt arg
        orz_task_data = {
            "prompt": "Solve 1+1",
            "solutions": [r"\boxed{994}"],
            "query_id": "q0",
            "task": "math",
        }
        self.assertEqual(
            math_mod.math_jsonl_reward_fn(
                "Solve 1+1",
                r"<think>maybe \boxed{123}</think>So the final answer is \boxed{994}.",
                [],
                [],
                **orz_task_data,
            ),
            1.0,
        )
        self.assertEqual(
            math_mod.math_jsonl_reward_fn(
                "Solve 1+1",
                r"<think>got \boxed{994}</think>Actually \boxed{123}.",
                [],
                [],
                **orz_task_data,
            ),
            0.0,
        )
        self.assertEqual(
            math_mod.math_jsonl_reward_fn(
                "p",
                r"scratch \boxed{1} <answer>\boxed{42}</answer>",
                [],
                [],
                answer="42",
            ),
            1.0,
        )

    def test_load_math_jsonl_dataset_and_max_length_filter(self):
        rows: list[dict[str, Any]] = [
            {"prompt": "short", "solutions": [r"\boxed{1}"]},
            {"prompt": "x" * 50, "solutions": [r"\boxed{2}"]},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            fp = Path(tmpdir) / "train.jsonl"
            fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ds = math_mod.load_math_jsonl_dataset(
                str(fp), tokenizer=_DummyTokenizer(), max_length=10
            )
            self.assertEqual(len(ds), 1)
            self.assertEqual(ds[0]["prompt"], "short")


if __name__ == "__main__":
    unittest.main()
