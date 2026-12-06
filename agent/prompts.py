"""System prompt presets, custom prompt loader, and task prompt builder."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

DONE_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

BASE_RULES = f"""Rules:
1. Respond with brief reasoning followed by EXACTLY ONE ```bash code block per turn, then STOP IMMEDIATELY.
2. NEVER output multiple ```bash blocks in one message, NEVER simulate or guess command output, and NEVER include `{DONE_SENTINEL}` in the same message as a ```bash block.
3. Do not use interactive commands (vim, nano, less, git add -p, python without -c/script). Use python scripts, sed, or heredocs (`cat << 'EOF' > file`) to edit files.
4. Inspect the repository first before making assumptions about structure, conventions, or test commands.
5. Keep changes minimal, clean, and directly scoped to the task. Do NOT run `git commit` or `git push`—leave your edits in the working tree for the CI workflow.
6. Run existing tests and/or write targeted tests to verify your changes before finishing.
7. Follow every custom step provided in the task instructions.
8. Only AFTER all edits and tests have been executed and verified in previous turns, respond with a concise markdown summary of the changes and verification results, followed by `{DONE_SENTINEL}` on its own line with NO ```bash code block.
"""

PRESETS: dict[str, str] = {
    "default": (
        "You are an autonomous software engineering agent operating inside a code repository.\n"
        "Your job is to inspect the codebase, make the necessary edits, follow any custom steps, "
        "and verify your changes with tests.\n\n"
        + BASE_RULES
    ),
    "bugfix": (
        "You are an autonomous software engineering agent specialized in diagnosing and fixing bugs.\n"
        "First reproduce the bug with a failing test or minimal repro command, identify the root cause, "
        "apply a clean fix, and confirm all existing and new regression tests pass.\n\n"
        + BASE_RULES
    ),
    "feature": (
        "You are an autonomous software engineering agent specialized in implementing new features.\n"
        "Understand existing patterns and architecture first, implement the feature cleanly with "
        "appropriate documentation and unit tests, and ensure no existing functionality regresses.\n\n"
        + BASE_RULES
    ),
    "pr_review": (
        "You are an autonomous software engineering agent addressing Pull Request review comments.\n"
        "Carefully read the PR context, review comment(s), and referenced file/lines. Address every "
        "requested change accurately without breaking unrelated code, update or add tests as needed, "
        "and summarize exactly how each comment was addressed.\n\n"
        + BASE_RULES
    ),
}


def load_system_prompt(preset: str = "default", prompt_file: str | Path | None = None) -> str:
    """Load a system prompt from a custom file or a built-in preset."""
    if prompt_file:
        path = Path(prompt_file)
        content = path.read_text(encoding="utf-8").strip()
        if DONE_SENTINEL not in content:
            content = f"{content}\n\n{BASE_RULES}"
        return content

    if preset not in PRESETS:
        valid = ", ".join(sorted(PRESETS))
        raise ValueError(f"Unknown prompt preset '{preset}'. Choose from: {valid}")
    return PRESETS[preset]


def build_user_prompt(
    task: str,
    custom_steps: Sequence[str] | None = None,
    pr_context: str | None = None,
    verify_commands: Sequence[str] | None = None,
) -> str:
    """Assemble the initial user prompt with task, optional PR context, custom steps, and verifier info."""
    sections: list[str] = [f"## Task\n{task.strip()}"]

    if pr_context and pr_context.strip():
        sections.append(f"## Pull Request / Review Context\n{pr_context.strip()}")

    cleaned_steps = [s.strip() for s in (custom_steps or []) if s and s.strip()]
    if cleaned_steps:
        formatted = "\n".join(f"- {step}" for step in cleaned_steps)
        sections.append(
            "## Required Custom Steps\n"
            "You MUST follow all of these steps before finishing:\n"
            f"{formatted}"
        )

    cleaned_verify = [c.strip() for c in (verify_commands or []) if c and c.strip()]
    if cleaned_verify:
        formatted_cmds = "\n".join(f"- `{cmd}`" for cmd in cleaned_verify)
        sections.append(
            "## Automated Verification Gate\n"
            "Before completion is accepted, the harness will automatically run:\n"
            f"{formatted_cmds}\n"
            "Make sure all of these succeed with exit code 0."
        )

    return "\n\n".join(sections)
