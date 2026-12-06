"""CLI entrypoint for local runs and GitHub Actions workflows."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from agent.env import BashEnv
from agent.loop import MiniSWEAgent, render_summary_markdown
from agent.prompts import PRESETS, load_system_prompt


def _load_dotenv_files(search_dirs: list[Path]) -> None:
    """Load .env and .env.local (without overriding existing env vars)."""
    seen: set[Path] = set()
    for base in search_dirs:
        for name in (".env", ".env.local"):
            env_file = (base / name).resolve()
            if env_file in seen or not env_file.is_file():
                continue
            seen.add(env_file)
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value


def _load_yaml_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _split_lines(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [line.strip().lstrip("- ").strip() for line in raw.splitlines() if line.strip()]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the reusable Mini SWE Agent on a codebase."
    )
    parser.add_argument("--task", default=os.getenv("AGENT_TASK", ""), help="Task instructions for the agent.")
    parser.add_argument("--task-file", help="Path to a file containing the task instructions.")
    parser.add_argument("--cwd", default=os.getenv("AGENT_CWD", "."), help="Working directory / target repo path.")
    parser.add_argument("--config", help="Optional YAML config file (defaults to <cwd>/.agent.yml if present).")
    parser.add_argument("--model", default=os.getenv("AGENT_MODEL", ""), help="LiteLLM model string.")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum agent turns.")
    parser.add_argument("--max-budget-usd", type=float, default=None, help="Maximum spend cap in USD.")
    parser.add_argument("--timeout", type=int, default=None, help="Per-command timeout in seconds.")
    parser.add_argument(
        "--prompt",
        choices=sorted(PRESETS.keys()),
        default=os.getenv("AGENT_PROMPT_PRESET", ""),
        help="Built-in system prompt preset.",
    )
    parser.add_argument("--prompt-file", default=os.getenv("AGENT_PROMPT_FILE", ""), help="Path to custom system prompt file.")
    parser.add_argument(
        "--custom-steps",
        default=os.getenv("AGENT_CUSTOM_STEPS", ""),
        help="Newline-separated custom steps the agent must follow.",
    )
    parser.add_argument("--custom-steps-file", help="Path to file containing custom steps (one per line).")
    parser.add_argument(
        "--verify-cmd",
        action="append",
        default=[],
        help="Verification command(s) run before completion is accepted (repeatable).",
    )
    parser.add_argument(
        "--pr-context-file",
        default=os.getenv("AGENT_PR_CONTEXT_FILE", ""),
        help="Optional file containing PR diff and review comment context.",
    )
    parser.add_argument(
        "--summary-file",
        default=os.getenv("AGENT_SUMMARY_FILE", ""),
        help="Optional path to write markdown summary of the run.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress step-by-step stdout logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv_files([Path.cwd(), Path(__file__).resolve().parent.parent])
    args = parse_args(argv)
    cwd = Path(args.cwd).resolve()
    _load_dotenv_files([cwd])

    config_path = Path(args.config) if args.config else (cwd / ".agent.yml")
    cfg = _load_yaml_config(config_path)

    # Resolve task
    task = args.task
    if args.task_file:
        task = Path(args.task_file).read_text(encoding="utf-8")
    if not task.strip():
        print("Error: No task provided via --task, --task-file, or AGENT_TASK.", file=sys.stderr)
        return 1

    # Resolve model, steps, budget, timeout (CLI > env > .agent.yml > defaults)
    model = args.model or cfg.get("model") or "anthropic/claude-sonnet-4-20250514"

    env_max_steps = os.getenv("MAX_STEPS")
    max_steps = (
        args.max_steps
        if args.max_steps is not None
        else (int(env_max_steps) if env_max_steps else int(cfg.get("max_steps", 25)))
    )

    env_budget = os.getenv("MAX_BUDGET_USD")
    max_budget_usd = (
        args.max_budget_usd
        if args.max_budget_usd is not None
        else (float(env_budget) if env_budget else (float(cfg["max_budget_usd"]) if "max_budget_usd" in cfg else None))
    )

    env_timeout = os.getenv("COMMAND_TIMEOUT")
    timeout = (
        args.timeout
        if args.timeout is not None
        else (int(env_timeout) if env_timeout else int(cfg.get("timeout", 60)))
    )

    # Resolve prompt
    prompt_file = args.prompt_file or cfg.get("prompt_file") or None
    if prompt_file and not Path(prompt_file).is_absolute():
        candidate = cwd / prompt_file
        if candidate.is_file():
            prompt_file = str(candidate)
    prompt_preset = args.prompt or cfg.get("prompt") or "default"
    system_prompt = load_system_prompt(preset=prompt_preset, prompt_file=prompt_file)

    # Resolve custom steps
    custom_steps: list[str] = []
    cfg_steps = cfg.get("custom_steps")
    if isinstance(cfg_steps, list):
        custom_steps.extend(str(s) for s in cfg_steps)
    elif isinstance(cfg_steps, str):
        custom_steps.extend(_split_lines(cfg_steps))
    if args.custom_steps_file:
        custom_steps.extend(_split_lines(Path(args.custom_steps_file).read_text(encoding="utf-8")))
    custom_steps.extend(_split_lines(args.custom_steps))

    # Resolve verify commands
    verify_cmds: list[str] = []
    cfg_verify = cfg.get("verify_cmd") or cfg.get("verify_commands")
    if isinstance(cfg_verify, list):
        verify_cmds.extend(str(c) for c in cfg_verify)
    elif isinstance(cfg_verify, str):
        verify_cmds.extend(_split_lines(cfg_verify))
    env_verify = os.getenv("AGENT_VERIFY_CMD")
    if env_verify:
        verify_cmds.extend(_split_lines(env_verify))
    verify_cmds.extend(args.verify_cmd)

    # Resolve PR context
    pr_context = None
    if args.pr_context_file and Path(args.pr_context_file).is_file():
        pr_context = Path(args.pr_context_file).read_text(encoding="utf-8")

    env = BashEnv(cwd=cwd, timeout=timeout)
    agent = MiniSWEAgent(
        model=model,
        env=env,
        max_steps=max_steps,
        max_budget_usd=max_budget_usd,
        system_prompt=system_prompt,
        verify_commands=verify_cmds,
        verbose=not args.quiet,
    )

    result = agent.run(task=task, custom_steps=custom_steps, pr_context=pr_context)

    if args.summary_file:
        summary_md = render_summary_markdown(result, task=task)
        summary_path = Path(args.summary_file)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(summary_md, encoding="utf-8")

    return 0 if result.success else 1


if __name__ == "__main__":
    sys.exit(main())
