# Expense Tracker — Hack Session Demo Repo

A deliberately broken mini-project used in **Lab 3: Agentic Harnesses**.

There are **two planted defects**:
1. A bug in `expense_tracker/report.py` — monthly totals are wrong (rounding is applied per-item instead of on the total, and the month filter has an off-by-one).
2. A failing test in `tests/test_report.py` that exposes it.

## The task you give every agent (identical wording each time)

> "The test suite is failing. Find the bug(s) in the monthly report logic,
> fix them, and run the tests to verify. Do not change the tests."

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install pytest
pytest -q        # you should see 2 failures before the fix
```

Clone this folder THREE times (one per harness) so each agent starts from
identical clean state:

```bash
cp -r demo-repo run-zcode
cp -r demo-repo run-droid
cp -r demo-repo run-local
```
