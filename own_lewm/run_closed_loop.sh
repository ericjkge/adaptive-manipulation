#!/bin/zsh
# Closed-loop budget sweep (local Mac/MPS run). Usage: ./run_closed_loop.sh "NAME|ARGS" ...
# Skips configs whose result exists. Episodes per task via EPS (default 20), first episode via FIRST (default 0).
cd "$(dirname "$0")"
EPS=${EPS:-20}; FIRST=${FIRST:-0}
for spec in "$@"; do
  name=${spec%%|*}; args=${spec#*|}
  f=results/compute/cl_${name}_ep${FIRST}-$((FIRST+EPS-1)).json
  [ -f $f ] && { echo "skip $f"; continue; }
  echo "=== $name ($args) $(date +%H:%M:%S)"
  $PY -u closed_loop_budget.py --lewm ../../ckpt/own_lewm/lewm.pt --gcbc ../../ckpt/own_lewm/policy_chunk5.pt \
    --episodes $EPS --first-ep $FIRST ${=args} --out $f 2>&1 | grep -E '^task|"success": [0-9.]+,|iters_per_replan|plan_sec_per|Traceback|Error'
done
echo SWEEP_DONE $(date +%H:%M:%S)
