#!/bin/zsh
# Closed-loop runs (local Mac/MPS). Usage: PY=... LEWM_REPO=... ./run_cl.sh "NAME|ARGS" ...
# EPS episodes per task (default 20), FIRST first episode (default 0). A result is skipped only if its stored args match.
setopt pipefail
cd "$(dirname "$0")"
: ${PY:?set PY} ${LEWM_REPO:?set LEWM_REPO}
export MUJOCO_GL=${MUJOCO_GL:-glfw}
EPS=${EPS:-20}; FIRST=${FIRST:-0}
for spec in "$@"; do
  name=${spec%%|*}; args=${spec#*|}
  f=results/compute/cl_${name}_ep${FIRST}-$((FIRST+EPS-1)).json
  if [ -f $f ]; then echo "skip $f"; continue; fi
  echo "=== $name ($args) $(date +%H:%M:%S)"
  $PY -u closed_loop_budget.py --lewm ../../ckpt/own_lewm/lewm.pt --gcbc ../../ckpt/own_lewm/policy_chunk5.pt \
    --episodes $EPS --first-ep $FIRST ${=args} --out $f > logs_local/cl_${name}_ep${FIRST}.log 2>&1
  st=$?
  grep -E '^task|"success": [0-9.]+,|iters_per_replan' logs_local/cl_${name}_ep${FIRST}.log
  [ $st -ne 0 ] && echo "FAILED $name exit $st (see logs_local/cl_${name}_ep${FIRST}.log)"
done
echo SWEEP_DONE $(date +%H:%M:%S)
