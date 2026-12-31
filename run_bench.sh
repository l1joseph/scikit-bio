#!/bin/bash
set -euo pipefail
cd /cosmos/nfs/home/l1joseph/scikit-bio/.claude/worktrees/dirmult-lme-vectorize

echo "=== node: $(hostname) ==="
date

find . -path ./.venv-lme -prune -o -name "__pycache__" -type d -print -exec rm -rf {} + 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1

echo "=== benchmark ==="
.venv-lme/bin/python bench_dirmult_lme.py

echo "=== test suite (DirMultLMETests) ==="
.venv-lme/bin/python -m pytest skbio/stats/composition/tests/test_dirmult.py -k DirMultLME -v

date
echo "=== done ==="
