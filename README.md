# Reusable Mini SWE Agent

A lightweight, reusable autonomous software engineering agent based on the single-shell `mini-SWE-agent` pattern. Run it locally against any folder/repo or trigger it via GitHub Actions to fix bugs, implement features, follow custom steps, open PRs, and automatically fix PR review comments.

## Project Structure

```text
.
├── agent/
│   ├── env.py                 # Cross-platform bash runner (timeouts, output truncation, Git Bash support)
│   ├── prompts.py             # Built-in personas (default, bugfix, feature, pr_review) + custom steps
│   ├── llm.py                 # LiteLLM client + ScriptedLLMClient for deterministic tests
│   ├── loop.py                # Core agent loop, verifier gate, budget cap, PR summary renderer
│   └── main.py                # CLI entrypoint (flags, env vars, optional .agent.yml config)
├── prompts/                   # Customizable markdown system prompt templates
├── .github/workflows/
│   ├── reusable-agent.yml     # Reusable workflow (workflow_call) for new-pr & pr-comment modes
│   └── agent.yml              # Caller workflow (issues, PR comments, inline review comments, manual dispatch)
├── test_sandbox/              # Separate sample project for testing bugfixes, features, and PR comments
├── tests/                     # Unit tests + E2E tests against an isolated copy of test_sandbox/
└── requirements.txt
```

## Local Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Set your LLM provider API key (any LiteLLM-supported provider):
   ```bash
   export ANTHROPIC_API_KEY=...   # or GEMINI_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY
   ```
3. Run against the separate `test_sandbox/` folder (automatically loads `test_sandbox/.agent.yml`):
   ```bash
   python -m agent.main \
     --cwd test_sandbox \
     --prompt bugfix \
     --model gemini/gemini-2.5-pro \
     --task "Fix calculate_total so tax is applied after discount, and add a regression test."
   ```

### Useful CLI Options

| Flag | Env Var | Purpose |
| --- | --- | --- |
| `--task` / `--task-file` | `AGENT_TASK` | Task prompt for the agent |
| `--cwd` | `AGENT_CWD` | Target repository or subfolder (default: `.`) |
| `--model` | `AGENT_MODEL` | LiteLLM model string |
| `--prompt` | `AGENT_PROMPT_PRESET` | `default`, `bugfix`, `feature`, `pr_review` |
| `--prompt-file` | `AGENT_PROMPT_FILE` | Custom markdown system prompt file |
| `--custom-steps` / `--custom-steps-file` | `AGENT_CUSTOM_STEPS` | Required checklist items injected into the prompt |
| `--verify-cmd` | `AGENT_VERIFY_CMD` | Verification command(s) that must pass before completion is accepted |
| `--max-steps` | `MAX_STEPS` | Turn cap (default: `25`) |
| `--max-budget-usd` | `MAX_BUDGET_USD` | Cumulative LiteLLM spend cap |
| `--summary-file` | `AGENT_SUMMARY_FILE` | Write markdown summary for PR descriptions / comment replies |

## GitHub Actions Setup

1. In GitHub: **Settings → Actions → General → Workflow permissions**, enable **Read and write permissions** and **Allow GitHub Actions to create and approve pull requests**.
2. Add your API key under **Settings → Secrets and variables → Actions** (`ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `OPENROUTER_API_KEY`).

### Built-in Triggers (`.github/workflows/agent.yml`)
- **Label an Issue** with `ai-fix` or `ai-feature` → opens a PR and links it on the issue.
- **Comment on a PR** (conversation or inline code review comment) starting with `/agent ...` or `@agent ...` → pushes a fix commit directly to the PR branch and replies with the commit SHA and summary.
- **Manual Dispatch** (`Actions → Mini SWE Agent → Run workflow`) → pass any custom task, custom steps, verifier command, working directory, or model.

### Reusing From Another Repository

Call `reusable-agent.yml` from any other repo and pass `agent_repo`:

```yaml
jobs:
  ai-task:
    uses: YOUR_ORG/YOUR_AGENT_REPO/.github/workflows/reusable-agent.yml@main
    with:
      agent_repo: YOUR_ORG/YOUR_AGENT_REPO
      mode: "new-pr"
      task: "Implement feature X"
      verify_cmd: "pytest"
      custom_steps: |
        Update CHANGELOG.md
        Keep functions typed
    secrets:
      GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
```

## Running the Test Suite

Run both the harness unit tests, the sandbox tests, and the end-to-end sandbox workflow tests:

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s test_sandbox/tests -t test_sandbox -v
```
