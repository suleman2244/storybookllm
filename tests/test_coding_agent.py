"""Unit tests for the Phase 3 Sandboxed Coding Agent."""

import json

from phase3_coding_agent.agent import CodingAgent, parse_tool_call
from phase3_coding_agent.tools import SandboxToolkit


def test_sandbox_blocks_path_traversal(tmp_path):
    tk = SandboxToolkit(tmp_path)
    res = tk.execute("write_file", {"path": "../../etc/evil.txt", "content": "nope"})
    assert res["ok"] is False
    assert "escapes sandbox" in res["error"]

    res_read = tk.execute("read_file", {"path": "../outside.txt"})
    assert res_read["ok"] is False


def test_sandbox_write_and_pytest(tmp_path):
    tk = SandboxToolkit(tmp_path)
    tk.write_file("math_utils.py", "def add(a, b):\n    return a + b\n")
    tk.write_file(
        "test_math.py",
        "from math_utils import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
    )
    listed = tk.list_files()
    assert set(listed["files"]) == {"math_utils.py", "test_math.py"}

    res = tk.run_pytest()
    assert res["ok"] is True
    assert "1 passed" in res["output"]


def test_parse_tool_call_handles_fences_and_noise():
    raw = 'Here is my next step:\n```json\n{"thought": "write code", "tool": "write_file", "args": {"path": "a.py", "content": "x = 1"}}\n```'
    parsed = parse_tool_call(raw)
    assert parsed["tool"] == "write_file"
    assert parsed["args"]["path"] == "a.py"


def test_parse_tool_call_xml_tags():
    raw = """<thought>Write a function with quotes</thought>
<tool>write_file</tool>
<path>sol.py</path>
<content>
def greet():
    return "hello 'world'"
</content>"""
    parsed = parse_tool_call(raw)
    assert parsed["tool"] == "write_file"
    assert parsed["args"]["path"] == "sol.py"
    assert "\"hello 'world'\"" in parsed["args"]["content"]


def test_coding_agent_self_correction_loop(tmp_path):
    """Simulate: write buggy code -> pytest fails -> fix bug -> pytest passes -> finish."""
    scripted = [
        json.dumps(
            {
                "thought": "Write initial implementation",
                "tool": "write_file",
                "args": {"path": "sol.py", "content": "def double(n):\n    return n + 1\n"},
            }
        ),
        json.dumps(
            {
                "thought": "Write pytest test",
                "tool": "write_file",
                "args": {
                    "path": "test_sol.py",
                    "content": "from sol import double\n\ndef test_double():\n    assert double(4) == 8\n",
                },
            }
        ),
        json.dumps({"thought": "Run tests", "tool": "run_pytest", "args": {}}),
        json.dumps(
            {
                "thought": "Fix bug discovered by pytest",
                "tool": "write_file",
                "args": {"path": "sol.py", "content": "def double(n):\n    return n * 2\n"},
            }
        ),
        json.dumps({"thought": "Re-run tests", "tool": "run_pytest", "args": {}}),
        json.dumps(
            {
                "thought": "All tests pass",
                "tool": "finish",
                "args": {"summary": "Implemented double(n) and verified 1 passing test."},
            }
        ),
    ]
    idx = {"i": 0}

    def mock_chat(_messages):
        out = scripted[idx["i"]]
        idx["i"] += 1
        return out

    agent = CodingAgent(chat_fn=mock_chat, workspace_dir=tmp_path, max_steps=8)
    result = agent.run("Write double(n) with pytest tests.")

    assert result["tests_passed"] is True
    assert len(result["steps"]) == 6
    assert result["steps"][2]["ok"] is False  # First pytest failed
    assert result["steps"][4]["ok"] is True   # Second pytest passed
    assert "verified 1 passing test" in result["summary"]
    assert len(result["files"]) == 2
