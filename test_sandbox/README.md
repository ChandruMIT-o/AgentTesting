# Test Sandbox (`test_sandbox/`)

A small, self-contained Python package for testing the Mini SWE Agent locally or in GitHub Actions without touching the agent harness itself.

## Run Tests Manually

```bash
python -m unittest discover -s tests -v
```

## Example Agent Runs Against This Sandbox

### 1. Bugfix task (tax applied before discount)
```bash
python -m agent.main \
  --cwd test_sandbox \
  --prompt bugfix \
  --task "Fix calculate_total so tax_rate is applied to the discounted subtotal instead of the pre-discount subtotal, and add a regression test."
```

### 2. Feature task with custom steps
```bash
python -m agent.main \
  --cwd test_sandbox \
  --prompt feature \
  --task "Add a format_receipt(items, discount_pct=0.0, tax_rate=0.0) function returning a readable multiline receipt string." \
  --custom-steps "Export format_receipt in src/__init__.py"
```

### 3. Simulated PR review comment
```bash
python -m agent.main \
  --cwd test_sandbox \
  --prompt pr_review \
  --task "Address review comment: validate that LineItem.name is non-empty in calculate_subtotal and add a test."
```
