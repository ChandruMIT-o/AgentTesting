"""Core mini-SWE-agent loop with deterministic verifier gate, budget cap, and summary rendering."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from agent.env import BashEnv
from agent.llm import LiteLLMClient, LLMClient
from agent.prompts import DONE_SENTINEL, build_user_prompt, load_system_prompt

BASH_BLOCK_RE = re.compile(r"```(?:bash|sh)\r?\n(.*?)```", re.DOTALL)


@dataclass
class CommandRecord:
    step: int
    command: str
    returncode: int
    timed_out: bool = False


@dataclass
class AgentResult:
    success: bool
    final_message: str
    steps_taken: int
    total_cost_usd: float = 0.0
    commands_run: list[CommandRecord] = field(default_factory=list)
    verification_passed: bool | None = None
    abort_reason: str | None = None


class MiniSWEAgent:
    """Single-shell autonomous software engineering agent."""

    def __init__(
        self,
        model: str = "gemini/gemini-3-flash-preview",
        env: BashEnv | None = None,
        max_steps: int = 25,
        max_budget_usd: float | None = None,
        system_prompt: str | None = None,
        verify_commands: Sequence[str] | None = None,
        llm_client: LLMClient | None = None,
        verbose: bool = True,
    ) -> None:
        self.model = model
        self.env = env or BashEnv()
        self.max_steps = max_steps
        self.max_budget_usd = max_budget_usd
        self.system_prompt = system_prompt or load_system_prompt("default")
        self.verify_commands = [c.strip() for c in (verify_commands or []) if c and c.strip()]
        self.llm: LLMClient = llm_client or LiteLLMClient(model=model)
        self.verbose = verbose

    def run(
        self,
        task: str,
        custom_steps: Sequence[str] | None = None,
        pr_context: str | None = None,
    ) -> AgentResult:
        user_prompt = build_user_prompt(
            task=task,
            custom_steps=custom_steps,
            pr_context=pr_context,
            verify_commands=self.verify_commands,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        total_cost = 0.0
        commands_run: list[CommandRecord] = []

        for step in range(1, self.max_steps + 1):
            resp = self.llm.complete(messages)
            total_cost += resp.cost_usd
            reply = resp.content
            messages.append({"role": "assistant", "content": reply})

            if self.verbose:
                cost_str = f" | cost=${total_cost:.4f}" if total_cost > 0 else ""
                print(f"\n--- Step {step}/{self.max_steps}{cost_str} ---\n{reply}", flush=True)

            if self.max_budget_usd is not None and total_cost > self.max_budget_usd:
                reason = (
                    f"Budget limit exceeded: ${total_cost:.4f} > ${self.max_budget_usd:.4f}."
                )
                return AgentResult(
                    success=False,
                    final_message=reason,
                    steps_taken=step,
                    total_cost_usd=total_cost,
                    commands_run=commands_run,
                    verification_passed=False if self.verify_commands else None,
                    abort_reason="budget_exceeded",
                )

            matches = BASH_BLOCK_RE.findall(reply)

            if DONE_SENTINEL in reply:
                if matches:
                    feedback = (
                        f"Format error: you included {len(matches)} ```bash block(s) AND {DONE_SENTINEL} "
                        "in the same message. Nothing was executed. Output ONLY ONE ```bash block per turn "
                        "and stop immediately to wait for real command output. Only output "
                        f"{DONE_SENTINEL} in a separate final turn with NO ```bash blocks."
                    )
                    messages.append({"role": "user", "content": feedback})
                    continue

                if not commands_run:
                    feedback = (
                        f"Completion rejected: you output {DONE_SENTINEL} without running any bash commands yet. "
                        "Inspect the repository, make the requested edits, and verify them with real commands first."
                    )
                    messages.append({"role": "user", "content": feedback})
                    continue

                verify_ok, verify_feedback = self._run_verification(step, commands_run)
                if verify_ok:
                    cleaned_reply = reply.replace(DONE_SENTINEL, "").strip()
                    return AgentResult(
                        success=True,
                        final_message=cleaned_reply,
                        steps_taken=step,
                        total_cost_usd=total_cost,
                        commands_run=commands_run,
                        verification_passed=True if self.verify_commands else None,
                    )

                if self.verbose:
                    print(f"\n[Verifier Gate Failed]\n{verify_feedback}", flush=True)
                messages.append({"role": "user", "content": verify_feedback})
                continue

            if len(matches) != 1:
                feedback = (
                    f"Format error: expected exactly 1 ```bash block, found {len(matches)}. "
                    f"Provide one bash block, or output {DONE_SENTINEL} if done."
                )
            else:
                cmd = matches[0].strip()
                result = self.env.run(cmd)
                commands_run.append(
                    CommandRecord(
                        step=step,
                        command=cmd,
                        returncode=result.returncode,
                        timed_out=result.timed_out,
                    )
                )
                feedback = f"Exit code: {result.returncode}\nOutput:\n{result.output}"

            messages.append({"role": "user", "content": feedback})

        return AgentResult(
            success=False,
            final_message=f"Reached max_steps ({self.max_steps}) without completing the task.",
            steps_taken=self.max_steps,
            total_cost_usd=total_cost,
            commands_run=commands_run,
            verification_passed=False if self.verify_commands else None,
            abort_reason="max_steps_reached",
        )

    def _run_verification(
        self,
        step: int,
        commands_run: list[CommandRecord],
    ) -> tuple[bool, str]:
        if not self.verify_commands:
            return True, ""

        failures: list[str] = []
        for cmd in self.verify_commands:
            res = self.env.run(cmd)
            commands_run.append(
                CommandRecord(
                    step=step,
                    command=f"[verify] {cmd}",
                    returncode=res.returncode,
                    timed_out=res.timed_out,
                )
            )
            if res.returncode != 0:
                failures.append(
                    f"Command `{cmd}` failed (exit code {res.returncode}):\n{res.output}"
                )

        if not failures:
            return True, ""

        joined = "\n\n".join(failures)
        feedback = (
            "Completion rejected by automated verification gate. "
            "Fix the failures below and verify again before outputting "
            f"{DONE_SENTINEL}:\n\n{joined}"
        )
        return False, feedback


def render_summary_markdown(result: AgentResult, task: str) -> str:
    """Format an AgentResult into markdown suitable for a PR description or comment reply."""
    status = "Completed" if result.success else f"Failed ({result.abort_reason or 'unknown'})"
    verify_label = (
        "Passed"
        if result.verification_passed is True
        else ("Failed" if result.verification_passed is False else "Not configured")
    )

    lines = [
        "### Mini SWE Agent Summary",
        "",
        f"- **Status:** {status}",
        f"- **Steps:** {result.steps_taken}",
        f"- **Verification Gate:** {verify_label}",
    ]
    if result.total_cost_usd > 0:
        lines.append(f"- **Estimated Cost:** ${result.total_cost_usd:.4f}")

    lines.extend(
        [
            "",
            "#### Agent Notes",
            result.final_message or "_No summary message provided._",
            "",
            "<details>",
            f"<summary>Commands executed ({len(result.commands_run)})</summary>",
            "",
        ]
    )

    for rec in result.commands_run:
        first_line = rec.command.splitlines()[0] if rec.command else ""
        if len(rec.command.splitlines()) > 1:
            first_line += " ..."
        lines.append(f"- Step {rec.step} (exit `{rec.returncode}`): `{first_line}`")

    lines.extend(["", "</details>", ""])
    return "\n".join(lines)
