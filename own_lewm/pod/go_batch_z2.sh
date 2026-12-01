#!/bin/bash
# Self-contained: setup from git branch results-for-eric, run batch Z2, serve results on :8000/<TOKEN>/
(sleep 10800; runpodctl remove pod $RUNPOD_POD_ID) > /dev/null 2>&1 &
mkdir -p /workspace/serve/<TOKEN>; cd /workspace
cat > srv.py <<'PY'
import http.server, os
T = '/<TOKEN>/'; D = '/workspace/serve' + T
class H(http.server.BaseHTTPRequestHandler):
    def _p(self):
        if not self.path.startswith(T) or '/' in self.path[len(T):] or '..' in self.path: return None
        return D + self.path[len(T):]
    def do_GET(self):
        p = self._p()
        if not p or not os.path.isfile(p): self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header('Content-Length', str(os.path.getsize(p))); self.end_headers()
        with open(p, 'rb') as f:
            while True:
                b = f.read(1 << 20)
                if not b: break
                self.wfile.write(b)
http.server.ThreadingHTTPServer(('0.0.0.0', 8000), H).serve_forever()
PY
nohup python3 srv.py > srv.log 2>&1 &
st() { echo "$1 $(date +%H:%M:%S)" >> /workspace/serve/<TOKEN>/status.txt; }
st START
{ set -ex
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git libegl1 libgl1 libglib2.0-0 libosmesa6 fonts-dejavu-core > /dev/null
pip install -q uv
git clone -q -b results-for-eric https://github.com/ericjkge/adaptive-manipulation.git
git clone -q https://github.com/lucas-maes/le-wm.git && git -C le-wm checkout -q 8edfeb3
uv venv -q -p 3.10 /workspace/venv; . /workspace/venv/bin/activate
uv pip install -q -r adaptive-manipulation/official_lewm/requirements.lock.txt
python - <<'PY'
from huggingface_hub import list_repo_files, hf_hub_download
import os, shutil
fs = list_repo_files('ericjkge/ogb-cube'); os.makedirs('/workspace/ckpt/own_lewm', exist_ok=True)
for name in ['lewm.pt', 'policy_chunk5.pt', 'waypoint_flow.pt']:
    cand = sorted([f for f in fs if f.endswith('/' + name) or f == name], key=lambda f: ('own_lewm' not in f, len(f)))
    shutil.copy(hf_hub_download('ericjkge/ogb-cube', cand[0]), f'/workspace/ckpt/own_lewm/{name}'); print(name, cand[0])
PY
md5sum /workspace/ckpt/own_lewm/*.pt adaptive-manipulation/checkpoints/waypoint_flow_g50.pt
} > /workspace/setup.log 2>&1 && st SETUP_DONE || { st SETUP_FAILED; cp /workspace/setup.log /workspace/serve/<TOKEN>/; exit 1; }
cd /workspace/adaptive-manipulation/own_lewm; . /workspace/venv/bin/activate
md5sum closed_loop_budget.py jobs_cudaZ2.txt >> /workspace/setup.log
( while sleep 120; do st "PROGRESS $(ls results/compute_cuda/cl_z2*.json 2>/dev/null | wc -l)/21"; done ) &
./run_pod.sh jobs_cudaZ2.txt 12 > /workspace/eval0.log 2>&1; st RUN_DONE
cp /workspace/eval0.log /workspace/setup.log logs_cuda/
tar czf /workspace/serve/<TOKEN>/resZ2.tgz results/compute_cuda/cl_z2*.json logs_cuda jobs_cudaZ2.txt
st PACKED
