# Video assets for the 5-minute project video

Everything here is about the final method: **image policy + learned waypoints + a score gate that decides when to plan**
(see [`../FINAL_REPORT_BRIEF.md`](../FINAL_REPORT_BRIEF.md)). Nothing here uses the latent policy.

## 1. Episode videos (`episodes/`)

New renders made for the video, using the same controllers as the report.
- **Episodes:** 50, the seeds of batch Z episodes 380–389 (10 per task, 5 tasks). These are the episodes the
  pre-registered results came from, re-run with the camera saved at 384 px.
- **Controllers, in display order:**

| Label in the video | What it is | Report number (300 episodes) |
|---|---|---|
| Image policy alone | Eric's goal-conditioned image policy, no waypoints, no planning | 14–20% |
| Original hierarchy | Eric's waypoint model (1 sample), CEM at every decision, no gripper fix | 9% |
| Plan everywhere | our waypoints (goals within 50, 32 samples), CEM at every decision | 28% |
| Random gate | CEM on a random 32% of decisions | 43.7% |
| **Score gate (ours)** | CEM only when the world model says the policy's guess misses the waypoint | **90.3%** |

- **Files:**
  - `episodes/compare/<seed>.mp4`: all five controllers side by side on the same episode (1,944 × 480).
  - `episodes/single/<controller>_<seed>.mp4`: one controller, one episode (384 × 480), for the 10 episodes where only
    the score gate succeeds (all 250 singles were rendered; the rest are on Shaurya's machine).
  - `episodes/index.json`: per episode and controller, success, steps, CEM iterations and decisions planned.
  - `episodes/results/`: the full per-episode logs (`cl_v*.json`), including the gate cost at every decision.
- **Overlay:** the bar under the title turns **orange when CEM is planning** this chunk and grey when the policy's
  action runs as is. The counter shows CEM iterations used so far. The goal image is in the top-right corner. The last
  frame says SUCCESS or FAILED.
- **Seed numbers:** seed = task × 1000 + episode, so `2384` is task 2, episode 384.
- **These 50 are a demo, not a new result.** Outcomes can differ slightly from batch Z on the same seed (goal images
  carry a little unseeded noise, see brief section 7). Use the report's 300-episode numbers in the video, not counts
  from these 50.

- **How these 50 came out:** score gate 45/50, random gate 24/50, plan everywhere 15/50, image policy alone 12/50,
  original hierarchy 9/50. Same ordering as the report.
- **Episodes where only the score gate succeeds** (good for side-by-sides): 1385, 2389, 3384, 3387, 4380, 4388,
  5381, 5384, 5385, 5388. In 1385 the gate plans on 5 of 15 decisions (50 CEM iterations) and finishes at step 71;
  plan everywhere spends 400 and times out.
- **Score-gate failures, for honesty:** 4381, 4384, 4387, 5380, 5389.

## 1b. Highlights (`highlights/`)

- `montage_five_controllers.mp4`: one episode per task (1385, 2389, 3384, 4380, 5384), all five controllers side by
  side, with a title card before each. About 1 minute.
- `plan_everywhere_vs_score_gate_<seed>.mp4`: two-up, 2× upscaled (1,542 × 960), for the main comparison. Watch the
  bar: planning everywhere is orange the whole time, the gate is grey until the cube is lifted.

## 2. Earlier proof-of-concept episodes (`early_proof_of_concept/`)

From the first stage of the project (expert "oracle" waypoints, before learned waypoints). Useful for the "what went
wrong first" part of the story: the planner without the gripper fix drops the cube while carrying; with the fix it
holds on. Same overlay, side by side in `compare/<seed>.mp4`. Seeds 1000–5002 (3 per task). Controllers: image policy alone; planner with expert
waypoints; planner + gripper fix. Good clip: `compare/4001.mp4` (only the gripper fix succeeds).

## 3. Charts (`charts/`, 1920 × 1080)

| File | Shows |
|---|---|
| `01_headline_batchZ.png` | the main result: plan everywhere 28.0%, random gate 43.7%, score gate 90.3%, with CEM iterations |
| `02_build_ladder.png` | how the system was built, one change per bar, 14% → 90% |
| `03_success_vs_compute.png` | success vs CEM iterations: score gate vs random gate at three budgets |
| `04_planning_by_phase.png` | where each gate plans: score gate 1% / 4% / 69% (free / near / carrying) vs random ~31% everywhere |
| `05_guess_cost_by_phase.png` | why it works: the policy's guess cost is 0.6 / 3.9 / 218 by phase; threshold 66.1 |
| `06_waypoint_goal_horizon.png` | waypoint model trained on nearer goals: 56.6% → 88.4% |
| `07_gate_cost_one_episode.png` | the gate cost at every decision of episode 1385 (the one in the montage), coloured by phase |

Made by `own_lewm/plot_video_figures.py`; every number is from the brief.

## 4. Diagrams

- `method_diagram/score_gate_method.png` (+ `.svg`, editable): one decision of the final method. Use this for the
  method slide.
- `primer_diagrams/*.png` (+ `svg/`): background diagrams from the project primer: the big picture (note: it predates
  the score gate and shows a generic "compute gate"), the image policy, pixel vs latent world models, LeWM training,
  the expert path in latent space, the MPC loop, CEM with policy proposals, flat vs hierarchical planning, the phases
  of a pick-and-place, the gripper fix, the paired McNemar test.

## 5. Primer media (`primer_media/`)

- `tasks_start_goal.png`: the 5 evaluation tasks, start and goal images as the robot sees them.
- `world_model_imagination_t0.png`, `_t25.png`: real future vs what LeWM predicts 5–20 steps ahead with the expert's
  actions vs random actions (each prediction shown as the nearest real frame).
- `expert_demo.mp4`: a scripted-expert pick-and-place, the kind of behaviour in the training data.
- `cam_front.png`, `view_256.png`, `view_depth.png`, `view_seg.png`: simulator camera views.
- The primer itself: https://claude.ai/artifact/TBDxKvYBw14EKrpFQG1c4R (private to Shaurya unless shared).

## Reproducing the renders

`own_lewm/jobs_video.txt` lists the 25 jobs (`closed_loop_budget.py ... --frame-size 384 --save-frames DIR`), run with
`own_lewm/run_pod.sh`; then `own_lewm/make_episode_videos.py FRAMES OUT --configs vpolicy="Image policy alone" ...`.
About 10 minutes on one RTX 4090.
