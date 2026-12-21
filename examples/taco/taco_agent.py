# SPDX-License-Identifier: Apache-2.0
"""Multi-turn Python coding agent workflow for TACO-verified RL on AReaL."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are an expert competitive programmer. Solve the programming problem in Python 3.\n"
    "You may use the `python_exec` tool to test your code or debug edge cases before finalizing.\n"
    "When you are ready, provide your final complete Python 3 solution inside a ```python ... ``` code block."
)

PYTHON_EXEC_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "python_exec",
        "description": (
            "Execute a Python 3 snippet in an isolated sandbox and return stdout, stderr, and exit code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python 3 source code to run.",
                },
                "stdin": {
                    "type": "string",
                    "description": "Optional standard input passed to the script.",
                },
            },
            "required": ["code"],
        },
    },
}

_CODE_BLOCK_RE = re.compile(
    r"```(?:python3?|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)
_MAX_TOOL_OUTPUT_CHARS = 2000

_FN_HARNESS = r"""
import inspect
import json
import sys

def _load_target(namespace, fn_name):
    if fn_name in namespace and callable(namespace[fn_name]):
        return namespace[fn_name]
    sol_cls = namespace.get("Solution")
    if isinstance(sol_cls, type):
        inst = sol_cls()
        if hasattr(inst, fn_name) and callable(getattr(inst, fn_name)):
            return getattr(inst, fn_name)
    raise AttributeError(f"Function {fn_name!r} not found")

def main():
    payload = json.loads(sys.stdin.read())
    code_path = payload["code_path"]
    fn_name = payload["fn_name"]
    raw_input = payload["input"]
    namespace = {"__name__": "__taco_solution__"}
    with open(code_path, "r", encoding="utf-8") as fh:
        source = fh.read()
    exec(compile(source, code_path, "exec"), namespace)
    target = _load_target(namespace, fn_name)
    args = raw_input
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = [args]
    if isinstance(args, list):
        try:
            sig = inspect.signature(target)
            n_params = len(sig.parameters)
        except Exception:
            n_params = -1
        if n_params == 1 and len(args) != 1:
            result = target(args)
        else:
            try:
                result = target(*args)
            except TypeError:
                result = target(args)
    else:
        result = target(args)
    sys.stdout.write(json.dumps({"ok": True, "result": result}, default=str))

if __name__ == "__main__":
    main()
"""


def _make_preexec_fn(mem_limit_mb: int, cpu_limit_s: int):
    def _limit() -> None:
        try:
            import resource

            if cpu_limit_s > 0:
                resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
            if mem_limit_mb > 0 and sys.platform.startswith("linux"):
                mem_bytes = mem_limit_mb * 1024 * 1024
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
        except Exception:
            pass

    return _limit


def run_python_code(
    code: str,
    *,
    stdin: str = "",
    timeout_s: float = 3.0,
    mem_limit_mb: int = 512,
) -> dict[str, Any]:
    """Execute Python code in an isolated temp directory with timeout and rlimits."""
    with tempfile.TemporaryDirectory(prefix="taco_exec_") as tmpdir:
        script_path = Path(tmpdir) / "solution.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                input=stdin,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                preexec_fn=_make_preexec_fn(mem_limit_mb, max(1, int(timeout_s) + 1)),
            )
            return {
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            stdout = (
                exc.stdout.decode(errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            stderr = (
                exc.stderr.decode(errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return {
                "returncode": -1,
                "stdout": stdout,
                "stderr": stderr + f"\nTimeoutExpired after {timeout_s:.1f}s",
                "timed_out": True,
            }
        except Exception as exc:
            return {
                "returncode": -1,
                "stdout": "",
                "stderr": repr(exc),
                "timed_out": False,
            }


def extract_python_code(text: str) -> str:
    """Extract the last fenced Python code block from an assistant response."""
    if not text:
        return ""
    matches = _CODE_BLOCK_RE.findall(text)
    if matches:
        return matches[-1].strip()
    return ""


def _normalize_stdio(text: str) -> list[str]:
    lines = [line.rstrip() for line in str(text).replace("\r\n", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _parse_input_output(raw: Any) -> tuple[list[Any], list[Any], str | None]:
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return [], [], None
        data = json.loads(raw)
    elif isinstance(raw, dict):
        data = raw
    else:
        return [], [], None
    inputs = data.get("inputs") or []
    outputs = data.get("outputs") or []
    fn_name = data.get("fn_name")
    if isinstance(fn_name, str):
        fn_name = fn_name.strip() or None
    else:
        fn_name = None
    return list(inputs), list(outputs), fn_name


def _select_indices(total: int, limit: int) -> list[int]:
    if total <= limit or limit <= 0:
        return list(range(total))
    step = total / float(limit)
    return [min(total - 1, int(i * step)) for i in range(limit)]


def _compare_fn_output(actual: Any, expected: Any) -> bool:
    if isinstance(expected, str):
        try:
            expected_parsed = json.loads(expected)
        except Exception:
            expected_parsed = expected
    else:
        expected_parsed = expected
    if actual == expected_parsed:
        return True
    if (
        isinstance(expected_parsed, list)
        and len(expected_parsed) == 1
        and actual == expected_parsed[0]
    ):
        return True
    if isinstance(actual, (int, float)) and isinstance(expected_parsed, (int, float)):
        return abs(float(actual) - float(expected_parsed)) <= 1e-5
    return str(actual).strip() == str(expected_parsed).strip()


def grade_solution(
    code: str,
    input_output: Any,
    *,
    max_cases: int = 16,
    case_timeout_s: float = 2.0,
    total_timeout_s: float = 20.0,
    mem_limit_mb: int = 512,
) -> tuple[int, int]:
    """Run candidate Python code against TACO test cases; return (passed, total)."""
    if not code.strip():
        return 0, 0
    inputs, outputs, fn_name = _parse_input_output(input_output)
    n_pairs = min(len(inputs), len(outputs))
    if n_pairs <= 0:
        return 0, 0

    indices = _select_indices(n_pairs, max_cases)
    deadline = time.monotonic() + total_timeout_s
    passed = 0

    with tempfile.TemporaryDirectory(prefix="taco_grade_") as tmpdir:
        sol_path = Path(tmpdir) / "solution.py"
        sol_path.write_text(code, encoding="utf-8")
        harness_path = Path(tmpdir) / "harness.py"
        if fn_name:
            harness_path.write_text(_FN_HARNESS, encoding="utf-8")

        for idx in indices:
            remaining = deadline - time.monotonic()
            if remaining <= 0.1:
                break
            timeout_s = min(case_timeout_s, remaining)
            inp = inputs[idx]
            exp = outputs[idx]
            if fn_name:
                payload = json.dumps(
                    {
                        "code_path": str(sol_path),
                        "fn_name": fn_name,
                        "input": inp,
                    }
                )
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", str(harness_path)],
                        input=payload,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        cwd=tmpdir,
                        preexec_fn=_make_preexec_fn(
                            mem_limit_mb, max(1, int(timeout_s) + 1)
                        ),
                    )
                except Exception:
                    continue
                if proc.returncode != 0:
                    continue
                try:
                    res = json.loads(proc.stdout)
                except Exception:
                    continue
                if res.get("ok") and _compare_fn_output(res.get("result"), exp):
                    passed += 1
            else:
                stdin_str = (
                    inp
                    if isinstance(inp, str)
                    else "\n".join(map(str, inp))
                    if isinstance(inp, list)
                    else str(inp)
                )
                exp_str = (
                    exp
                    if isinstance(exp, str)
                    else "\n".join(map(str, exp))
                    if isinstance(exp, list)
                    else str(exp)
                )
                try:
                    proc = subprocess.run(
                        [sys.executable, "-I", str(sol_path)],
                        input=stdin_str,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        cwd=tmpdir,
                        preexec_fn=_make_preexec_fn(
                            mem_limit_mb, max(1, int(timeout_s) + 1)
                        ),
                    )
                except Exception:
                    continue
                if proc.returncode == 0 and _normalize_stdio(
                    proc.stdout
                ) == _normalize_stdio(exp_str):
                    passed += 1

    return passed, len(indices)


def _format_tool_result(res: dict[str, Any]) -> str:
    parts = [f"exit_code: {res['returncode']}"]
    if res.get("timed_out"):
        parts.append("status: timed_out")
    if res.get("stdout"):
        parts.append(f"stdout:\n{res['stdout'][:_MAX_TOOL_OUTPUT_CHARS]}")
    if res.get("stderr"):
        parts.append(f"stderr:\n{res['stderr'][:_MAX_TOOL_OUTPUT_CHARS]}")
    return "\n".join(parts)


class TacoAgent:
    """OpenAI-compatible multi-turn TACO coding agent for AReaL PPOTrainer."""

    def __init__(
        self,
        *,
        max_turns: int = 6,
        tool_timeout_s: float = 3.0,
        case_timeout_s: float = 2.0,
        grade_timeout_s: float = 20.0,
        max_cases: int = 16,
        **kwargs,
    ):
        self.max_turns = max(1, int(max_turns))
        self.tool_timeout_s = float(tool_timeout_s)
        self.case_timeout_s = float(case_timeout_s)
        self.grade_timeout_s = float(grade_timeout_s)
        self.max_cases = max(1, int(max_cases))
        self.completion_kwargs = kwargs.copy()
        self.completion_kwargs.pop("max_tokens", None)

    async def run(self, data: dict[str, Any], **extra_kwargs) -> float:
        client = extra_kwargs.get("client")
        if client is None:
            from openai import AsyncOpenAI

            http_client = extra_kwargs.get("http_client")
            base_url = extra_kwargs.get("base_url") or os.getenv("OPENAI_BASE_URL")
            api_key = extra_kwargs.get("api_key") or os.getenv("OPENAI_API_KEY")
            client = AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                http_client=http_client,
                max_retries=0,
            )

        question = str(
            data.get("query") or data.get("question") or data.get("prompt") or ""
        ).strip()
        if not question:
            raise ValueError("TacoAgent requires non-empty query/question/prompt")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        last_code = ""
        tool_calls_count = 0

        for turn in range(self.max_turns):
            try:
                comp = await client.chat.completions.create(
                    model="default",
                    messages=messages,
                    tools=[PYTHON_EXEC_TOOL],
                    tool_choice="auto",
                    **self.completion_kwargs,
                )
            except Exception:
                break

            choices = getattr(comp, "choices", None) or []
            if not choices:
                break
            msg = choices[0].message
            content = getattr(msg, "content", None) or ""
            reasoning_content = getattr(msg, "reasoning_content", None)
            tool_calls = getattr(msg, "tool_calls", None) or []

            if hasattr(msg, "model_dump"):
                assistant_entry: dict[str, Any] = msg.model_dump(exclude_none=True)
            else:
                assistant_entry = {"role": "assistant", "content": content}
                if reasoning_content is not None:
                    assistant_entry["reasoning_content"] = reasoning_content
                if tool_calls:
                    serialized_tcs = []
                    for tc in tool_calls:
                        fn = getattr(tc, "function", None)
                        serialized_tcs.append(
                            {
                                "id": getattr(tc, "id", None)
                                or f"call_{turn}_{tool_calls_count}",
                                "type": getattr(tc, "type", "function"),
                                "function": {
                                    "name": getattr(fn, "name", "") if fn else "",
                                    "arguments": getattr(fn, "arguments", "{}")
                                    if fn
                                    else "{}",
                                },
                            }
                        )
                    assistant_entry["tool_calls"] = serialized_tcs
            messages.append(assistant_entry)

            extracted = extract_python_code(content)
            if extracted:
                last_code = extracted

            if not tool_calls:
                break

            for tc in assistant_entry.get("tool_calls") or []:
                tool_calls_count += 1
                tc_id = str(tc["id"])
                fn_name = str(tc["function"]["name"])
                raw_args = tc["function"]["arguments"]
                try:
                    args = (
                        json.loads(raw_args)
                        if isinstance(raw_args, str)
                        else dict(raw_args)
                    )
                except Exception:
                    args = {}

                if fn_name == "python_exec":
                    snippet = str(args.get("code") or "")
                    stdin_str = str(args.get("stdin") or "")
                    if snippet.strip():
                        last_code = snippet.strip()
                    exec_res = await asyncio.to_thread(
                        run_python_code,
                        snippet,
                        stdin=stdin_str,
                        timeout_s=self.tool_timeout_s,
                    )
                    tool_out = _format_tool_result(exec_res)
                else:
                    tool_out = f"Unsupported tool: {fn_name}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name or "python_exec",
                        "content": tool_out,
                    }
                )

        passed, total = await asyncio.to_thread(
            grade_solution,
            last_code,
            data.get("input_output"),
            max_cases=self.max_cases,
            case_timeout_s=self.case_timeout_s,
            total_timeout_s=self.grade_timeout_s,
        )
        return 1.0 if (total > 0 and passed == total) else 0.0
