# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for TACO multi-turn concat trajectory merging."""

from __future__ import annotations

import asyncio
import json
import sys
import types
import unittest
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from examples.taco.taco_agent import TacoAgent  # noqa: E402


class _FakeFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


class _FakeToolCall:
    def __init__(self, call_id: str, name: str, arguments: str):
        self.id = call_id
        self.type = "function"
        self.function = _FakeFunction(name, arguments)

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(exclude_none=exclude_none),
        }


class _FakeMessage:
    """Mimics ``openai.types.chat.ChatCompletionMessage``."""

    def __init__(
        self,
        *,
        content: str,
        tool_calls: list[_FakeToolCall] | None = None,
        role: str = "assistant",
        refusal: str | None = None,
    ):
        self.role = role
        self.content = content
        self.tool_calls = tool_calls
        self.refusal = refusal

    def model_dump(self, *, exclude_none: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "tool_calls": (
                [tc.model_dump(exclude_none=exclude_none) for tc in self.tool_calls]
                if self.tool_calls is not None
                else None
            ),
            "refusal": self.refusal,
        }
        if exclude_none:
            return {k: v for k, v in data.items() if v is not None}
        return data


class _FakeChoice:
    def __init__(self, message: _FakeMessage):
        self.message = message


class _FakeCompletion:
    def __init__(self, completion_id: str, message: _FakeMessage):
        self.id = completion_id
        self.choices = [_FakeChoice(message)]


class _MiniQwen3Tokenizer:
    """Minimal byte-level tokenizer with ``<|im_end|>`` EOS and Qwen3.8 thinking template."""

    EOS_ID = 256
    EOS_TOKEN = "<|im_end|>"

    def __init__(self):
        self.eos_token_id = self.EOS_ID

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        parts = text.split(self.EOS_TOKEN)
        for idx, part in enumerate(parts):
            tokens.extend(part.encode("utf-8"))
            if idx < len(parts) - 1:
                tokens.append(self.EOS_ID)
        return tokens

    def render_messages(self, messages: list[dict[str, Any]]) -> list[int]:
        chunks: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content") or ""
            if role == "tool":
                chunks.append(
                    f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response>{self.EOS_TOKEN}\n"
                )
            elif role == "assistant":
                tcs = msg.get("tool_calls") or []
                tc_str = "".join(
                    f"<tool_call>{tc['function']['name']}:{tc['function']['arguments']}</tool_call>"
                    for tc in tcs
                )
                chunks.append(
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}{tc_str}{self.EOS_TOKEN}\n"
                )
            else:
                chunks.append(f"<|im_start|>{role}\n{content}{self.EOS_TOKEN}\n")
        chunks.append("<|im_start|>assistant\n<think>\n")
        return self.encode("".join(chunks))


def _find_kth(tokens: list[int], target: int, k: int) -> int:
    seen = 0
    for i, tok in enumerate(tokens):
        if tok == target:
            seen += 1
            if seen == k:
                return i
    return -1


@dataclass
class _RecordedTurn:
    turn_id: str
    messages: list[dict[str, Any]]
    output_message_list: list[dict[str, Any]]
    parent: _RecordedTurn | None
    input_tokens: list[int]
    output_tokens: list[int]


class _FakeConcatProxyClient:
    """Reproduces AReaL's ``InteractionCache`` strict-prefix matching & concat tokens."""

    def __init__(self, scripted_turns: list[tuple[str, _FakeMessage]]):
        self._scripted = list(scripted_turns)
        self._tokenizer = _MiniQwen3Tokenizer()
        self.turns: list[_RecordedTurn] = []
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    async def _create(self, *, messages: list[dict[str, Any]], **kwargs):
        # Resolve parent via exact prefix rule identical to InteractionCache.__setitem__
        parent: _RecordedTurn | None = None
        for cand in sorted(self.turns, key=lambda x: len(x.messages), reverse=True):
            parent_data = cand.messages + cand.output_message_list
            if len(parent_data) <= len(messages) and messages[: len(parent_data)] == parent_data:
                parent = cand
                break

        raw_output_text, out_msg = self._scripted[len(self.turns)]
        all_tokens = self._tokenizer.render_messages(messages)
        if parent is not None:
            parent_tokens = parent.input_tokens + parent.output_tokens
            parent_eos_num = parent_tokens.count(self._tokenizer.eos_token_id)
            trunc_idx = _find_kth(all_tokens, self._tokenizer.eos_token_id, parent_eos_num)
            assert trunc_idx != -1 and trunc_idx + 1 < len(all_tokens)
            input_tokens = parent_tokens + all_tokens[trunc_idx + 1 :]
        else:
            input_tokens = all_tokens

        output_tokens = self._tokenizer.encode(raw_output_text) + [
            self._tokenizer.eos_token_id
        ]
        turn_id = f"chatcmpl-turn-{len(self.turns) + 1}"
        self.turns.append(
            _RecordedTurn(
                turn_id=turn_id,
                messages=deepcopy(messages),
                output_message_list=[out_msg.model_dump(exclude_none=True)],
                parent=parent,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        )
        return _FakeCompletion(turn_id, out_msg)

    def export_concat_leaves(self) -> list[_RecordedTurn]:
        has_children = {t.parent.turn_id for t in self.turns if t.parent is not None}
        return [t for t in self.turns if t.turn_id not in has_children]


def _merged_loss_mask(leaf: _RecordedTurn) -> tuple[list[int], list[int]]:
    if leaf.parent is None:
        return (
            leaf.input_tokens + leaf.output_tokens,
            [0] * len(leaf.input_tokens) + [1] * len(leaf.output_tokens),
        )
    _, parent_mask = _merged_loss_mask(leaf.parent)
    delta_len = len(leaf.input_tokens) - len(parent_mask)
    assert delta_len > 0
    return (
        leaf.input_tokens + leaf.output_tokens,
        parent_mask + [0] * delta_len + [1] * len(leaf.output_tokens),
    )


class TestTacoConcat(unittest.TestCase):
    def test_taco_agent_3turn_merges_into_single_concat_leaf(self) -> None:
        tc1 = _FakeToolCall(
            "call_1",
            "python_exec",
            json.dumps({"code": "print(int(input()) * 2)", "stdin": "21\n"}),
        )
        tc2 = _FakeToolCall(
            "call_2",
            "python_exec",
            json.dumps({"code": "print(int(input()) * 2)", "stdin": "0\n"}),
        )
        scripted = [
            (
                "Let me test doubling.\n</think>\n\n<tool_call>python_exec</tool_call>",
                _FakeMessage(content="Let me test doubling.\n</think>\n\n", tool_calls=[tc1]),
            ),
            (
                "Edge case zero check.\n</think>\n\n<tool_call>python_exec</tool_call>",
                _FakeMessage(content="Edge case zero check.\n</think>\n\n", tool_calls=[tc2]),
            ),
            (
                "Looks right!\n</think>\n\n```python\nprint(int(input()) * 2)\n```",
                _FakeMessage(
                    content="Looks right!\n</think>\n\n```python\nprint(int(input()) * 2)\n```",
                    tool_calls=None,
                ),
            ),
        ]
        proxy_client = _FakeConcatProxyClient(scripted)
        agent = TacoAgent(max_turns=6)
        sample = {
            "query": "Read an integer n and print 2*n.",
            "input_output": json.dumps({"inputs": ["5\n", "0\n"], "outputs": ["10\n", "0\n"]}),
        }

        reward = asyncio.run(agent.run(sample, client=proxy_client))
        self.assertEqual(reward, 1.0)
        self.assertEqual(len(proxy_client.turns), 3)

        # Strict parent-child linkage: turn3 -> turn2 -> turn1
        t1, t2, t3 = proxy_client.turns
        self.assertIsNone(t1.parent)
        self.assertIs(t2.parent, t1)
        self.assertIs(t3.parent, t2)

        # Concat export returns ONLY the single leaf trajectory (eliminating 3x inflation)
        leaves = proxy_client.export_concat_leaves()
        self.assertEqual([leaf.turn_id for leaf in leaves], [t3.turn_id])

        seq_tokens, loss_mask = _merged_loss_mask(leaves[0])
        self.assertEqual(len(seq_tokens), len(loss_mask))
        # Exact assistant tokens across all 3 turns have loss_mask == 1
        expected_assistant_tokens = (
            len(t1.output_tokens) + len(t2.output_tokens) + len(t3.output_tokens)
        )
        self.assertEqual(sum(loss_mask), expected_assistant_tokens)
        # Total merged tokens are far smaller than individual sum across all 3 turns
        individual_total = sum(
            len(t.input_tokens) + len(t.output_tokens) for t in proxy_client.turns
        )
        self.assertLess(len(seq_tokens), individual_total)
        # Prefix of turn 2 & turn 3 preserves turn 1's exact thinking tokens verbatim
        self.assertEqual(t2.input_tokens[: len(t1.input_tokens) + len(t1.output_tokens)], t1.input_tokens + t1.output_tokens)
        self.assertEqual(t3.input_tokens[: len(t2.input_tokens) + len(t2.output_tokens)], t2.input_tokens + t2.output_tokens)

    def test_taco_npu_yaml_uses_concat_and_group_grpo(self) -> None:
        cfg_path = ROOT / "examples" / "taco" / "taco_grpo_npu.yaml"
        text = cfg_path.read_text(encoding="utf-8")
        self.assertIn("chat_template_type: concat", text)
        self.assertIn("export_style: concat", text)
        self.assertIn("keep_all_reasoning: true", text)
        self.assertIn("mean_level: group", text)
        self.assertIn("std_level: group", text)
        self.assertIn("std_unbiased: true", text)
        self.assertIn("adv_norm: null", text)


if __name__ == "__main__":
    unittest.main()
