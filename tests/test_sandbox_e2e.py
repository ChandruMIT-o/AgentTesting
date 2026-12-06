"""End-to-end tests running MiniSWEAgent against an isolated copy of test_sandbox/."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent.env import BashEnv
from agent.llm import ScriptedLLMClient
from agent.loop import MiniSWEAgent, render_summary_markdown
from agent.prompts import DONE_SENTINEL, load_system_prompt

REPO_ROOT = Path(__file__).resolve().parent.parent
SANDBOX_SRC = REPO_ROOT / "test_sandbox"


class TestSandboxEndToEnd(unittest.TestCase):
    def _copy_sandbox(self, tmp_dir: str) -> Path:
        dest = Path(tmp_dir) / "sandbox"
        shutil.copytree(SANDBOX_SRC, dest)
        return dest

    def test_bugfix_workflow_with_verifier_gate_on_sandbox(self) -> None:
        """Simulates fixing the tax-after-discount bug in test_sandbox with a live unittest verifier gate."""
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = self._copy_sandbox(tmp)

            fix_cmd = r"""python - << 'EOF'
from pathlib import Path

invoice = Path("src/invoice.py")
text = invoice.read_text(encoding="utf-8")
old = "tax_amount = subtotal * tax_rate  # BUG: should be discounted * tax_rate"
new = "tax_amount = discounted * tax_rate"
assert old in text
invoice.write_text(text.replace(old, new), encoding="utf-8")

tests = Path("tests/test_invoice.py")
t_text = tests.read_text(encoding="utf-8")
addition = '''
    def test_total_applies_tax_after_discount(self) -> None:
        items = [LineItem("Monitor", 200.0, 1)]
        # 200 - 10% = 180; + 10% tax = 198.0
        self.assertEqual(calculate_total(items, discount_pct=10.0, tax_rate=0.1), 198.0)
'''
marker = 'if __name__ == "__main__":'
assert marker in t_text
tests.write_text(t_text.replace(marker, addition + "\n\n" + marker), encoding="utf-8")
EOF"""

            llm = ScriptedLLMClient(
                [
                    "Inspecting the sandbox files.\n```bash\nls -la src tests\n```",
                    f"Fixing tax calculation and adding regression test.\n```bash\n{fix_cmd}\n```",
                    "Running unit tests.\n```bash\npython -m unittest discover -s tests -v\n```",
                    (
                        "Fixed `calculate_total` in `src/invoice.py` so tax is computed on the discounted subtotal "
                        "and added `test_total_applies_tax_after_discount`.\n\n"
                        f"{DONE_SENTINEL}"
                    ),
                ]
            )

            agent = MiniSWEAgent(
                env=BashEnv(cwd=sandbox, timeout=30),
                llm_client=llm,
                max_steps=10,
                system_prompt=load_system_prompt("bugfix"),
                verify_commands=["python -m unittest discover -s tests -v"],
                verbose=False,
            )

            result = agent.run(
                task="Fix calculate_total so tax is applied after discount, and add a regression test.",
                custom_steps=["Add a regression test in tests/test_invoice.py."],
            )

            self.assertTrue(result.success, result.final_message)
            self.assertTrue(result.verification_passed)

            # Double-check actual runtime behavior in the modified sandbox
            check = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from src.invoice import LineItem, calculate_total; "
                    "assert calculate_total([LineItem('Monitor', 200.0, 1)], discount_pct=10.0, tax_rate=0.1) == 198.0",
                ],
                cwd=sandbox,
                capture_output=True,
                text=True,
            )
            self.assertEqual(check.returncode, 0, check.stderr)

    def test_pr_review_comment_workflow_on_sandbox(self) -> None:
        """Simulates addressing a PR review comment with custom steps and verifying summary output."""
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = self._copy_sandbox(tmp)

            edit_cmd = r"""python - << 'EOF'
from pathlib import Path

invoice = Path("src/invoice.py")
text = invoice.read_text(encoding="utf-8")
old = "    for item in items:\n"
new = "    for item in items:\n        if not item.name.strip():\n            raise ValueError('LineItem name cannot be empty')\n"
assert old in text
invoice.write_text(text.replace(old, new, 1), encoding="utf-8")

tests = Path("tests/test_invoice.py")
t_text = tests.read_text(encoding="utf-8")
addition = '''
    def test_subtotal_rejects_blank_name(self) -> None:
        with self.assertRaises(ValueError):
            calculate_subtotal([LineItem("   ", 10.0, 1)])
'''
marker = 'if __name__ == "__main__":'
tests.write_text(t_text.replace(marker, addition + "\n\n" + marker), encoding="utf-8")
EOF"""

            llm = ScriptedLLMClient(
                [
                    f"Addressing review comment on LineItem.name validation.\n```bash\n{edit_cmd}\n```",
                    (
                        "Addressed review comment:\n"
                        "- Validated non-empty `LineItem.name` in `calculate_subtotal`.\n"
                        "- Added `test_subtotal_rejects_blank_name`.\n\n"
                        f"{DONE_SENTINEL}"
                    ),
                ]
            )

            agent = MiniSWEAgent(
                env=BashEnv(cwd=sandbox, timeout=30),
                llm_client=llm,
                max_steps=8,
                system_prompt=load_system_prompt("pr_review"),
                verify_commands=["python -m unittest discover -s tests -v"],
                verbose=False,
            )

            result = agent.run(
                task="Address review comment: reject blank LineItem.name in calculate_subtotal.",
                pr_context="File: `src/invoice.py` (line 18)\nReviewer: Please validate that item.name is non-empty.",
                custom_steps=["Add a unit test covering blank item names."],
            )

            self.assertTrue(result.success, result.final_message)
            self.assertTrue(result.verification_passed)

            summary = render_summary_markdown(result, task="PR review comment fix")
            self.assertIn("Validated non-empty `LineItem.name`", summary)
            self.assertIn("Verification Gate:** Passed", summary)


if __name__ == "__main__":
    unittest.main()
