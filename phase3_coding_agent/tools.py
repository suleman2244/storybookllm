"""Sandboxed filesystem and execution tools for the Phase 3 Coding Agent.

Every file operation is strictly confined to `workspace_dir` (path-traversal
attempts like `../` are rejected), and Python/pytest executions run in a
subprocess with a strict timeout.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, List


class SandboxToolkit:
    """Safe, isolated toolset operating inside a single sandbox directory."""

    def __init__(self, workspace_dir: str | Path, timeout_seconds: int = 12) -> None:
        self.root = Path(workspace_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds

    def _safe_path(self, rel_path: str) -> Path:
        clean = rel_path.strip().lstrip("/")
        if not clean:
            raise ValueError("Path cannot be empty.")
        target = (self.root / clean).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Access denied: '{rel_path}' escapes sandbox.") from exc
        return target

    def list_files(self) -> Dict:
        files: List[str] = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts:
                files.append(str(p.relative_to(self.root)))
        return {"ok": True, "files": files}

    def read_file(self, path: str) -> Dict:
        target = self._safe_path(path)
        if not target.exists():
            return {"ok": False, "error": f"File not found: {path}"}
        content = target.read_text(encoding="utf-8", errors="replace")
        return {"ok": True, "path": path, "content": content[:8000]}

    def write_file(self, path: str, content: str) -> Dict:
        target = self._safe_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "path": path, "bytes": len(content.encode("utf-8"))}

    def run_python(self, path: str) -> Dict:
        target = self._safe_path(path)
        if not target.exists():
            return {"ok": False, "exit_code": 1, "output": f"File not found: {path}"}
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(target)],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "output": combined[:4000] or "(no output)",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "exit_code": -1,
                "output": f"Timed out after {self.timeout_seconds}s",
            }

    def run_pytest(self, target: str = ".") -> Dict:
        safe_target = "." if target.strip() in ("", ".") else str(self._safe_path(target))
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache_agent", safe_target],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            combined = (proc.stdout + "\n" + proc.stderr).strip()
            return {
                "ok": proc.returncode == 0,
                "exit_code": proc.returncode,
                "output": combined[:4000] or "(no output)",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "exit_code": -1,
                "output": f"pytest timed out after {self.timeout_seconds}s",
            }

    def snapshot_files(self) -> List[Dict[str, str]]:
        """Return all non-cache text files inside the sandbox for UI display."""
        out: List[Dict[str, str]] = []
        for rel in self.list_files()["files"]:
            p = self.root / rel
            out.append(
                {
                    "path": rel,
                    "content": p.read_text(encoding="utf-8", errors="replace")[:12000],
                }
            )
        return out

    def execute(self, tool: str, args: dict) -> Dict:
        """Dispatch a parsed tool call safely."""
        try:
            if tool == "list_files":
                return self.list_files()
            if tool == "read_file":
                return self.read_file(str(args.get("path", "")))
            if tool == "write_file":
                return self.write_file(
                    str(args.get("path", "")),
                    str(args.get("content", "")),
                )
            if tool == "run_python":
                return self.run_python(str(args.get("path", "")))
            if tool == "run_pytest":
                return self.run_pytest(str(args.get("target", ".")))
            return {"ok": False, "error": f"Unknown tool: {tool}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
