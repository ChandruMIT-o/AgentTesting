"""Subprocess bash environment with timeouts, output truncation, and cross-platform bash discovery."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass
class ExecResult:
    returncode: int
    output: str
    timed_out: bool = False


def find_bash_executable() -> str | None:
    """Locate a bash executable across Linux, macOS, and Windows (Git Bash / MSYS2)."""
    on_path = shutil.which("bash")
    if on_path:
        # On Windows, WSL's system32\bash.exe can fail if no distro is installed; prefer Git Bash if present.
        if os.name == "nt" and on_path.lower().endswith(r"\system32\bash.exe"):
            git_bash = _find_windows_git_bash()
            if git_bash:
                return git_bash
        return on_path

    if os.name == "nt":
        return _find_windows_git_bash()
    return None


def _find_windows_git_bash() -> str | None:
    candidates = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Git" / "bin" / "bash.exe",
        Path(os.environ.get("LocalAppData", "")) / "Programs" / "Git" / "bin" / "bash.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


class BashEnv:
    """Executes single-turn bash commands inside a working directory with guardrails."""

    def __init__(
        self,
        cwd: str | Path = ".",
        timeout: int = 60,
        max_output_chars: int = 12000,
        env: Mapping[str, str] | None = None,
        bash_path: str | None = None,
    ) -> None:
        self.cwd = str(Path(cwd).resolve())
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.extra_env = dict(env) if env else {}
        self.bash_path = bash_path or find_bash_executable()

    def run(self, command: str) -> ExecResult:
        merged_env = os.environ.copy()
        merged_env.update(self.extra_env)

        try:
            if self.bash_path:
                proc = subprocess.run(
                    [self.bash_path, "-c", command],
                    cwd=self.cwd,
                    env=merged_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                )
            else:
                proc = subprocess.run(
                    command,
                    shell=True,
                    cwd=self.cwd,
                    env=merged_env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout,
                )
            combined = (proc.stdout or "") + (proc.stderr or "")
            return ExecResult(proc.returncode, self._truncate(combined), timed_out=False)
        except subprocess.TimeoutExpired as exc:
            partial_out = ""
            if exc.stdout:
                partial_out += exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode("utf-8", errors="replace")
            if exc.stderr:
                partial_out += exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode("utf-8", errors="replace")
            msg = f"Command timed out after {self.timeout}s."
            if partial_out.strip():
                msg = f"{msg}\nPartial output:\n{partial_out}"
            return ExecResult(124, self._truncate(msg), timed_out=True)

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text
        half = self.max_output_chars // 2
        omitted = len(text) - self.max_output_chars
        return f"{text[:half]}\n\n... [{omitted} chars omitted] ...\n\n{text[-half:]}"
