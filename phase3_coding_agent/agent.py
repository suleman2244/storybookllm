"""Sandboxed ReAct Coding Agent powered by Qwen2.5-Coder-3B-Instruct-4bit (MLX).

Architecture:
    User Task
       │
       ▼
    ┌──────────────────────────────────────────┐
    │  Agent Loop (up to max_steps)            │
    │   1. LLM emits JSON: thought+tool+args   │
    │   2. SandboxToolkit executes tool safely │
    │   3. Result / traceback fed back to LLM  │
    │   4. Repeat until tests pass & finish()  │
    └──────────────────────────────────────────┘

Run from CLI:
    uv run python -m phase3_coding_agent.agent \\
        --task "Write a Python function is_palindrome(s) with pytest tests and verify they pass."
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .tools import SandboxToolkit

DEFAULT_CODER_MODEL = "mlx-community/Qwen2.5-Coder-3B-Instruct-4bit"

SYSTEM_PROMPT = """You are a concise, reliable autonomous Python coding agent working inside a sandboxed workspace.

Emit ONE action per turn using these exact XML-style tags:
<thought>brief reasoning about the next step</thought>
<tool>TOOL_NAME</tool>
<args>
...tool parameters...
</args>

Available tools:
1. write_file — write a file:
<tool>write_file</tool>
<path>solution.py</path>
<content>
def example():
    return 1
</content>

2. read_file — read a file:
<tool>read_file</tool>
<path>solution.py</path>

3. run_python — run a python file:
<tool>run_python</tool>
<path>solution.py</path>

4. run_pytest — run pytest in the sandbox:
<tool>run_pytest</tool>
<target>.</target>

5. list_files — list files in sandbox:
<tool>list_files</tool>

6. finish — call ONLY after run_pytest succeeds:
<tool>finish</tool>
<summary>concise summary of what was built and verified</summary>

Rules:
- Always write clean Python code AND a `test_*.py` pytest file.
- Always run `run_pytest` before calling `finish`.
- If `run_pytest` fails, read the traceback, fix the file with `write_file`, and re-run `run_pytest`.
- Emit ONLY ONE tool call per turn."""


def _tag_value(text: str, tag: str) -> Optional[str]:
    m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else None


def parse_tool_call(raw: str) -> Dict[str, Any]:
    """Extract a structured tool call from XML tags (preferred) or JSON."""
    text = raw.strip()

    tool = _tag_value(text, "tool")
    if tool:
        thought = _tag_value(text, "thought") or ""
        args: Dict[str, Any] = {}
        for key in ("path", "content", "target", "summary"):
            val = _tag_value(text, key)
            if val is not None:
                args[key] = val
        return {"thought": thought.strip(), "tool": tool.strip(), "args": args}

    # Fallback: JSON format
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]

    parsed = json.loads(text)
    if not isinstance(parsed, dict) or "tool" not in parsed:
        raise ValueError("Tool call must contain a <tool>...</tool> tag or JSON 'tool' field.")
    return {
        "thought": str(parsed.get("thought", "")),
        "tool": str(parsed["tool"]).strip(),
        "args": parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
    }


def make_mlx_chat_fn(
    model_id: str = DEFAULT_CODER_MODEL,
    max_tokens: int = 700,
    temperature: float = 0.2,
) -> Callable[[List[Dict[str, str]]], str]:
    """Lazy-load an MLX instruction model and return a chat(messages) callable."""
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(model_id)
    sampler = make_sampler(temp=temperature)

    def chat_fn(messages: List[Dict[str, str]]) -> str:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return generate(
            model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler
        ).strip()

    return chat_fn


class CodingAgent:
    """ReAct-style coding agent with sandboxed execution and self-correction."""

    def __init__(
        self,
        chat_fn: Callable[[List[Dict[str, str]]], str],
        workspace_dir: Optional[str | Path] = None,
        max_steps: int = 8,
    ) -> None:
        self.chat_fn = chat_fn
        self.max_steps = max_steps
        self._temp_dir = None
        if workspace_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="storyllm_agent_")
            workspace_dir = self._temp_dir.name
        self.toolkit = SandboxToolkit(workspace_dir)

    def run(self, task: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {task.strip()}"},
        ]

        steps: List[Dict[str, Any]] = []
        summary = ""
        tests_passed = False

        for step_idx in range(1, self.max_steps + 1):
            raw = self.chat_fn(messages)
            messages.append({"role": "assistant", "content": raw})

            try:
                call = parse_tool_call(raw)
            except Exception as exc:
                obs = {"ok": False, "error": f"Invalid JSON tool call: {exc}. Output ONLY valid JSON."}
                steps.append(
                    {
                        "step": step_idx,
                        "thought": "(parse error)",
                        "tool": "invalid",
                        "args": {},
                        "observation": obs,
                        "ok": False,
                    }
                )
                messages.append({"role": "user", "content": f"Observation: {json.dumps(obs)}"})
                continue

            tool = call["tool"]
            args = call["args"]
            thought = call["thought"]

            if tool == "finish":
                if not tests_passed and step_idx < self.max_steps:
                    obs = {
                        "ok": False,
                        "error": "Cannot finish before running run_pytest with all tests passing. Write a test_*.py file if needed and call <tool>run_pytest</tool>.",
                    }
                    steps.append(
                        {
                            "step": step_idx,
                            "thought": thought,
                            "tool": "finish (blocked)",
                            "args": args,
                            "observation": obs,
                            "ok": False,
                        }
                    )
                    messages.append(
                        {"role": "user", "content": f"Observation: {json.dumps(obs)}"}
                    )
                    continue
                summary = str(args.get("summary") or thought or "Task completed.")
                steps.append(
                    {
                        "step": step_idx,
                        "thought": thought,
                        "tool": "finish",
                        "args": args,
                        "observation": {"ok": True},
                        "ok": True,
                    }
                )
                break

            obs = self.toolkit.execute(tool, args)
            if tool == "run_pytest":
                tests_passed = bool(obs.get("ok"))

            steps.append(
                {
                    "step": step_idx,
                    "thought": thought,
                    "tool": tool,
                    "args": args,
                    "observation": obs,
                    "ok": bool(obs.get("ok")),
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"Observation ({tool}):\n{json.dumps(obs, ensure_ascii=False)}",
                }
            )

        if not summary:
            summary = (
                "Completed task and verified tests pass."
                if tests_passed
                else "Reached step limit; inspect the step trace and generated files."
            )

        return {
            "task": task,
            "summary": summary,
            "tests_passed": tests_passed,
            "steps": steps,
            "files": self.toolkit.snapshot_files(),
            "elapsed": round(time.perf_counter() - t0, 2),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 3 Sandboxed Coding Agent.")
    parser.add_argument(
        "--task",
        type=str,
        default="Write a Python function to check if brackets ()[]{} are balanced, write pytest tests, and verify they pass.",
    )
    parser.add_argument("--model", type=str, default=DEFAULT_CODER_MODEL)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--workspace", type=Path, default=None)
    args = parser.parse_args()

    print(f"Loading coding model: {args.model}")
    chat_fn = make_mlx_chat_fn(model_id=args.model)
    agent = CodingAgent(chat_fn=chat_fn, workspace_dir=args.workspace, max_steps=args.max_steps)
    result = agent.run(args.task)

    print(f"\n=== Completed in {result['elapsed']}s | Tests passed: {result['tests_passed']} ===")
    for s in result["steps"]:
        status = "OK" if s["ok"] else "ERR"
        print(f"  [{s['step']}] {s['tool']} ({status}) — {s['thought']}")
    print(f"\nSummary: {result['summary']}")


if __name__ == "__main__":
    main()
