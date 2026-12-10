---
question: pip install torch fails with no matching distribution
category: setup
topic: pip install torch fails
answered_by: UTUTOR
date: 2026-12-04
url: https://example.slack.com/archives/C_SETUP/p2
---

## Question

pip install torch fails with no matching distribution

## Answer

Use Python 3.11; torch has no wheel for 3.13 yet. Recreate the venv with python3.11 -m venv .venv.
