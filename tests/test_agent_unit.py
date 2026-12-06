"""Unit tests for the Mini SWE Agent harness and workflow definitions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from agent.env import BashEnv
from agent.llm import ScriptedLLMClient, parse_retry_delay_seconds
from agent.loop import MiniSWEAgent, render_summary_markdown
from agent.prompts import DONE_SENTINEL, build_user_prompt, load_system_prompt

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestBashEnv(unittest.TestCase):
    def test_runs_command_and_captures_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = BashEnv(cwd=tmp, timeout=15)
            res = env.run("echo hello-agent")
            self.assertEqual(res.returncode, 0)
            self.assertIn("hello-agent", res.output)
            self.assertFalse(res.timed_out)

    def test_truncates_large_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = BashEnv(cwd=tmp, timeout=15, max_output_chars=200)
            res = env.run("python -c \"print('A' * 1000)\"")
            self.assertEqual(res.returncode, 0)
            self.assertIn("chars omitted", res.output)
            self.assertLess(len(res.output), 260)

    def test_timeout_returns_124(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = BashEnv(cwd=tmp, timeout=1)
            res = env.run("python -c \"import time; time.sleep(5)\"")
            self.assertEqual(res.returncode, 124)
            self.assertTrue(res.timed_out)
            self.assertIn("timed out", res.output.lower())


class TestPrompts(unittest.TestCase):
    def test_load_presets_and_custom_file(self) -> None:
        for preset in ("default", "bugfix", "feature", "pr_review"):
            prompt = load_system_prompt(preset=preset)
            self.assertIn(DONE_SENTINEL, prompt)

        with tempfile.TemporaryDirectory() as tmp:
            custom_file = Path(tmp) / "custom.md"
            custom_file.write_text("Custom persona instructions.", encoding="utf-8")
            prompt = load_system_prompt(prompt_file=custom_file)
            self.assertIn("Custom persona instructions.", prompt)
            self.assertIn(DONE_SENTINEL, prompt)

    def test_build_user_prompt_includes_all_sections(self) -> None:
        prompt = build_user_prompt(
            task="Fix bug X",
            custom_steps=["Step 1", "Step 2"],
            pr_context="File: app.py line 10",
            verify_commands=["python -m unittest"],
        )
        self.assertIn("## Task", prompt)
        self.assertIn("## Pull Request / Review Context", prompt)
        self.assertIn("## Required Custom Steps", prompt)
        self.assertIn("- Step 1", prompt)
        self.assertIn("## Automated Verification Gate", prompt)
        self.assertIn("`python -m unittest`", prompt)


class TestMiniSWEAgentLoop(unittest.TestCase):
    def test_recovers_from_format_error_and_completes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = ScriptedLLMClient(
                [
                    "Oops, I forgot to include a bash block.",
                    "Let me create the file.\n```bash\necho ok > hello.txt\n```",
                    f"Created `hello.txt`.\n\n{DONE_SENTINEL}",
                ]
            )
            agent = MiniSWEAgent(env=BashEnv(cwd=tmp), llm_client=llm, max_steps=5, verbose=False)
            result = agent.run("Create hello.txt")

            self.assertTrue(result.success)
            self.assertEqual(result.steps_taken, 3)
            self.assertEqual((Path(tmp) / "hello.txt").read_text(encoding="utf-8").strip(), "ok")

    def test_verifier_gate_rejects_until_fixed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = ScriptedLLMClient(
                [
                    "Inspecting workspace.\n```bash\nls -la\n```",
                    f"Done prematurely.\n{DONE_SENTINEL}",
                    "Fixing missing flag file.\n```bash\necho ready > ready.txt\n```",
                    f"Now ready.\n{DONE_SENTINEL}",
                ]
            )
            agent = MiniSWEAgent(
                env=BashEnv(cwd=tmp),
                llm_client=llm,
                max_steps=6,
                verify_commands=["test -f ready.txt"],
                verbose=False,
            )
            result = agent.run("Ensure ready.txt exists")

            self.assertTrue(result.success)
            self.assertTrue(result.verification_passed)
            self.assertEqual(result.steps_taken, 4)
            # Verify the failure feedback was sent to the LLM before turn 3
            third_turn_messages = llm.recorded_messages[2]
            self.assertIn("Completion rejected by automated verification gate", third_turn_messages[-1]["content"])

    def test_rejects_done_sentinel_with_bash_blocks_in_same_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = ScriptedLLMClient(
                [
                    (
                        "Step A\n```bash\necho a > a.txt\n```\n"
                        "Step B\n```bash\necho b > b.txt\n```\n"
                        f"All done!\n{DONE_SENTINEL}"
                    ),
                    "Doing one command properly.\n```bash\necho real > real.txt\n```",
                    f"Created real.txt.\n{DONE_SENTINEL}",
                ]
            )
            agent = MiniSWEAgent(env=BashEnv(cwd=tmp), llm_client=llm, max_steps=5, verbose=False)
            result = agent.run("Create real.txt")

            self.assertTrue(result.success)
            self.assertEqual(result.steps_taken, 3)
            self.assertFalse((Path(tmp) / "a.txt").exists())
            self.assertEqual((Path(tmp) / "real.txt").read_text(encoding="utf-8").strip(), "real")

    def test_rejects_done_sentinel_without_any_commands_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = ScriptedLLMClient(
                [
                    f"Already done without checking.\n{DONE_SENTINEL}",
                    "Checking.\n```bash\necho ok > ok.txt\n```",
                    f"Verified.\n{DONE_SENTINEL}",
                ]
            )
            agent = MiniSWEAgent(env=BashEnv(cwd=tmp), llm_client=llm, max_steps=5, verbose=False)
            result = agent.run("Create ok.txt")

            self.assertTrue(result.success)
            self.assertEqual(result.steps_taken, 3)
            self.assertEqual((Path(tmp) / "ok.txt").read_text(encoding="utf-8").strip(), "ok")

    def test_budget_cap_aborts_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = ScriptedLLMClient(
                [
                    "Step 1\n```bash\necho 1\n```",
                    "Step 2\n```bash\necho 2\n```",
                ],
                cost_per_call=0.60,
            )
            agent = MiniSWEAgent(
                env=BashEnv(cwd=tmp),
                llm_client=llm,
                max_steps=5,
                max_budget_usd=1.00,
                verbose=False,
            )
            result = agent.run("Do expensive work")

            self.assertFalse(result.success)
            self.assertEqual(result.abort_reason, "budget_exceeded")
            self.assertAlmostEqual(result.total_cost_usd, 1.20, places=4)

    def test_summary_markdown_rendering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = ScriptedLLMClient(
                [
                    "Inspecting.\n```bash\necho hi\n```",
                    f"All done.\n{DONE_SENTINEL}",
                ],
                cost_per_call=0.05,
            )
            agent = MiniSWEAgent(env=BashEnv(cwd=tmp), llm_client=llm, verbose=False)
            result = agent.run("Say hi")
            md = render_summary_markdown(result, task="Say hi")
            self.assertIn("### Mini SWE Agent Summary", md)
            self.assertIn("Completed", md)
            self.assertIn("All done.", md)
            self.assertIn("echo hi", md)


class TestWorkflowYamlValidity(unittest.TestCase):
    def test_parse_retry_delay_seconds(self) -> None:
        msg1 = "Quota exceeded. Please retry in 23.264285668s."
        self.assertAlmostEqual(parse_retry_delay_seconds(msg1, 15.0), 25.264285668, places=3)
        msg2 = '{"retryDelay": "18s"}'
        self.assertAlmostEqual(parse_retry_delay_seconds(msg2, 15.0), 20.0, places=3)
        self.assertEqual(parse_retry_delay_seconds("no delay here", 15.0), 15.0)

    def test_github_workflows_are_valid_yaml(self) -> None:
        workflows_dir = REPO_ROOT / ".github" / "workflows"
        for filename in ("reusable-agent.yml", "agent.yml"):
            path = workflows_dir / filename
            self.assertTrue(path.is_file(), f"Missing workflow: {path}")
            parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict)
            # Note: PyYAML parses unquoted `on:` as boolean True
            on_key = "on" if "on" in parsed else True
            self.assertIn(on_key, parsed)
            self.assertIn("jobs", parsed)


if __name__ == "__main__":
    unittest.main()
