set -e
cd /cosmos/nfs/home/l1joseph/scikit-bio/.claude/worktrees/dirmult-lme-vectorize
export PYTHONDONTWRITEBYTECODE=1
P=./.venv-lme/bin/python
echo "=== fast bench_s ==="
$P -u scratch_e2e_rerun.py fast out/rerun_fast_s.pkl bench_s
echo "=== ref bench_s ==="
$P -u scratch_e2e_rerun.py ref out/rerun_ref_s.pkl bench_s
echo "=== fast bench_l ==="
$P -u scratch_e2e_rerun.py fast out/rerun_fast_l.pkl bench_l
echo "=== ref bench_l ==="
$P -u scratch_e2e_rerun.py ref out/rerun_ref_l.pkl bench_l
echo RERUN_DONE
