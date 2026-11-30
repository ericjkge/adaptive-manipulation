#!/bin/bash
# Runs closed_loop_budget.py jobs in parallel on the CUDA pod. Each line of the jobs file: NAME FIRST_EP ARGS...
# Usage: ./run_pod.sh jobs.txt [parallel]
cd "$(dirname "$0")"; . /workspace/venv/bin/activate
export MUJOCO_GL=egl LEWM_REPO=/workspace/le-wm CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p results/compute_cuda logs_cuda
run() { name=$1; first=$2; shift 2; f=results/compute_cuda/cl_${name}_ep${first}-$((first+19)).json
  [ -f $f ] && { echo "skip $f"; return; }
  python -u closed_loop_budget.py --lewm /workspace/ckpt/own_lewm/lewm.pt --gcbc /workspace/ckpt/own_lewm/policy_chunk5.pt \
    --episodes 20 --first-ep $first --device cuda --seed-per-episode --deterministic "$@" --out $f > logs_cuda/${name}_ep${first}.log 2>&1 \
    && echo "OK $name $first $(grep -m1 '"success"' logs_cuda/${name}_ep${first}.log)" || echo "FAILED $name $first"; }
export -f run
grep -v '^#' $1 | grep -v '^$' | xargs -P ${2:-8} -L 1 bash -c 'run "$@"' _
echo ALL_DONE $(date +%H:%M:%S)
