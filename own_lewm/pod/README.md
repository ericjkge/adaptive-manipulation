# Pod launch scripts

Self-contained scripts used to run experiments on a single RunPod GPU pod (image
`runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, one RTX 4090, port 8000 exposed). Each script:

1. starts a 3-hour watchdog that deletes the pod (`runpodctl remove pod $RUNPOD_POD_ID`), so a forgotten pod cannot run up cost;
2. serves results over HTTP on port 8000 under a random path (`<TOKEN>`, replaced here; pick any random string);
3. clones this repo (they ran from branch `results-for-eric`, since merged into `main`; use `-b main` now) and LeWM (`lucas-maes/le-wm` at `8edfeb3`), installs
   `official_lewm/requirements.lock.txt`, and downloads `lewm.pt`, `policy_chunk5.pt` and `waypoint_flow.pt` from HF
   `ericjkge/ogb-cube` (the 50-step waypoint model comes from `checkpoints/` in this repo);
4. runs a job file with `../run_pod.sh` and packs the results into a tarball.

| Script | What it ran | Time on one RTX 4090 |
|---|---|---|
| `go_batch_z2.sh` | batch Z2 (`../jobs_cudaZ2.txt`, 21 jobs × 100 episodes) | about 25 min after a 6 min setup |
| `go_video_renders.sh` | the video renders (`../jobs_video.txt`) and `make_episode_videos.py` | about 15 min |

Launch: copy the script to the pod and run `nohup bash go.sh > /workspace/go.log 2>&1 &`. Progress is in
`/workspace/serve/<TOKEN>/status.txt`.

Earlier batches (A–Z) were run the same way with their own `jobs_cuda*.txt` files; the job files carry the
pre-registration headers.
