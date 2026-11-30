#!/bin/bash
# Second environment (visual-cube-double-v0): runs closed_loop_budget.py jobs in parallel across all GPUs on the pod.
# Each line of the jobs file: NAME FIRST_EP ARGS... ; THR_Q25/Q50/Q75 are replaced by the calibration quantiles in gate_thr.json.
# Usage: ./run_podX.sh jobs_cudaX.txt [parallel]
cd "$(dirname "$0")"; . /workspace/venv/bin/activate
export MUJOCO_GL=egl LEWM_REPO=/workspace/le-wm CUBLAS_WORKSPACE_CONFIG=:4096:8 NGPU=$(nvidia-smi -L | wc -l)
X=/workspace/runs; q() { python -c "import json; print(json.load(open('$X/gate_thr.json'))['$1'])"; }; Q25=$(q q25); Q50=$(q q50); Q75=$(q q75)
mkdir -p results/compute_cudaX logs_cudaX
run() { idx=$1; name=$2; first=$3; shift 3; g=$((idx % NGPU)); f=results/compute_cudaX/cl_${name}_ep${first}-$((first+19)).json
  [ -f $f ] && { echo "skip $f"; return; }
  CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g python -u closed_loop_budget.py --env visual-cube-double-v0 --no-expert \
    --lewm /workspace/runs/lewm_double/lewm_final.pt --gcbc /workspace/runs/gcbc_any.pt \
    --episodes 20 --first-ep $first --device cuda --seed-per-episode --deterministic "$@" --out $f > logs_cudaX/${name}_ep${first}.log 2>&1 \
    && echo "OK $name $first $(grep -m1 '"success"' logs_cudaX/${name}_ep${first}.log)" || echo "FAILED $name $first"; }
export -f run
grep -v '^#' $1 | grep -v '^$' | sed "s/THR_Q25/$Q25/g; s/THR_Q50/$Q50/g; s/THR_Q75/$Q75/g" | awk '{print NR-1, $0}' | xargs -P ${2:-16} -L 1 bash -c 'run "$@"' _
echo ALL_DONE $(date +%H:%M:%S)
