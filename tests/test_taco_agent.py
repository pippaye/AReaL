# SPDX-License-Identifier: Apache-2.0
"""Offline unit tests for examples.taco.taco_agent."""

from __future__ import annotations

import json
import types
import unittest

from examples.taco.taco_agent import (
    TacoAgent,
    extract_python_code,
    grade_solution,
    run_python_code,
)


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _FakeClient:
    def __init__(self, responses):
        self.completions = _FakeCompletions(responses)
        self.chat = types.SimpleNamespace(completions=self.completions)


def _make_resp(content: str, tool_calls=None):
    msg = types.SimpleNamespace(
        content=content,
        reasoning_content=None,
        tool_calls=tool_calls or [],
    )
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class TestTacoAgent(unittest.IsolatedAsyncioTestCase):
    def test_extract_python_code(self):
        text = "First try:\n```python\nprint(1)\n```\nFinal:\n```python\nprint(2)\n```"
        self.assertEqual(extract_python_code(text), "print(2)")
        self.assertEqual(extract_python_code("no code"), "")

    def test_run_python_code_and_stdio_grading(self):
        res = run_python_code("a, b = map(int, input().split())\nprint(a + b)", stdin="3 4\n")
        self.assertEqual(res["returncode"], 0)
        self.assertEqual(res["stdout"].strip(), "7")

        io_spec = json.dumps({"inputs": ["1 2\n", "10 20\n"], "outputs": ["3\n", "30\n"]})
        passed, total = grade_solution(
            "a, b = map(int, input().split())\nprint(a + b)", io_spec
        )
        self.assertEqual((passed, total), (2, 2))

    def test_fn_grading(self):
        io_spec = {
            "fn_name": "add",
            "inputs": [[1, 2], [5, 7]],
            "outputs": [3, 12],
        }
        passed, total = grade_solution("def add(a, b):\n    return a + b\n", io_spec)
        self.assertEqual((passed, total), (2, 2))

    async def test_multiturn_tool_loop(self):
        tc = types.SimpleNamespace(
            id="call_1",
            type="function",
            function=types.SimpleNamespace(
                name="python_exec",
                arguments=json.dumps({"code": "print(1 + 2)", "stdin": ""}),
            ),
        )
        client = _FakeClient(
            [
                _make_resp("Let me test.", tool_calls=[tc]),
                _make_resp("```python\na, b = map(int, input().split())\nprint(a + b)\n```"),
            ]
        )
        agent = TacoAgent(max_turns=4)
        reward = await agent.run(
            {
                "query": "Read two ints and print their sum.",
                "input_output": json.dumps({"inputs": ["4 5\n"], "outputs": ["9\n"]}),
            },
            client=client,
        )
        self.assertEqual(reward, 1.0)
        self.assertEqual(len(client.completions.calls), 2)
        # Second turn must include the tool output message
        second_msgs = client.completions.calls[1]["messages"]
        self.assertTrue(any(m.get("role") == "tool" and "3" in m.get("content", "") for m in second_msgs))


if __name__ == "__main__":
    unittest.main()
