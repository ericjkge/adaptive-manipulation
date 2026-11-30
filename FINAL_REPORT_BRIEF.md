# Final report brief: image policy + learned waypoints + a learned "when to plan" gate

**Read this first.** This is the single source for the final project report (MIT 6.4212) and for any write-up built from
it. It was written for Lovick (and his agent), who is writing the report. It covers what the system is, every result the
report should use, how each was measured, what is and is not new, and the caveats.

- **Scope (agreed with Eric, 2026-11-30):** the report is about an **image policy** combined with a **world-model
  planner**, with **learned waypoints** making planning tractable, and two learned decisions about planning compute:
  - the **phase detectors** decide *where* planning can matter;
  - the **score gate** decides *when* it is needed.
- **Set aside:** a latent-space policy (an inverse-dynamics MLP on world-model latents) reached higher success (about
  97%), but it is close to existing work and complicates the story. It is documented separately in
  [`SIDE_RESULTS_latent_policy.md`](SIDE_RESULTS_latent_policy.md). **Do not use it in the main report.** Every number
  below comes from configurations that do not use it.
- **Headline update from batch Y (section 5.4–5.5):**
  - Where you plan matters a lot: planning everywhere drops success from 90% to 58% while doubling compute.
  - The score gate alone, with no free detector, recovers all of it: 90.0% at a quarter of plan-everywhere's compute.
    In free space the guess is already good, so the gate stops planning there by itself.
  - The phase detector is still needed for the gripper ("held") and is the right tool if you always plan. The gate is
    the simpler, training-free way to get "where" and "when" together.
- **Second environment (two cubes, section 5.9):** a negative result so far. The retrained system solves 0 of 100
  calibration episodes. A reduced test-episode run is in progress; fill in section 5.9 when it lands.
- **Long-form record:** `own_lewm/results/compute/README.md` (Updates 1–10) has every run and test in detail. This brief
  is self-contained; the README is for checking.

---

## 1. The story in one paragraph

Learned policies are fast but unreliable. A planner that searches with a learned world model is more reliable but
expensive, and it cannot plan far ahead. We combine the two on long-horizon, pixel-based cube pick-and-place
(OGBench `visual-cube-single`):
- A **flow-matching waypoint model** proposes a latent subgoal a few steps ahead, so the planner only needs to plan
  5 steps at a time (the hierarchy).
- An **image goal-conditioned policy** proposes an action chunk.
- **CEM in the LeWM world model's latent space** refines the chunk toward the waypoint.

Two findings make this work:
1. Training the waypoint model on **nearby goals** (within 50 steps) instead of the whole trajectory raises success
   from 57% to 88%. Far-goal training makes the generator ignore its goal.
2. The policy's guesses are good in free space but poor while carrying the cube, where planning rescues them
   (15% → 90%).

We then make planning compute adaptive with two learned, camera-only decisions:
- **Phase detectors** (logistic regressions on the world-model latent) hand free-space motion to the policy and plan
  only near the cube or while holding it.
- A training-free **score gate** spends one world-model call to check whether the policy's own guess already reaches
  the waypoint, and runs CEM only if it does not.

Where planning happens matters: planning at every step scores only 58%, vs 90% with the free-space hand-off
(pre-registered, 600 episodes), at more than twice the compute.

On 300 new, pre-registered episodes, the gate:
- keeps success (90.0% vs 90.3% for always planning) with **53% of the CEM iterations**;
- beats a random gate that plans on the same share of decisions by **21 points** (90.0% vs 68.7%, p < 10⁻⁹);
- plans almost only while the cube is held.

Without the free detector, the gate alone reaches the same 90% at the same compute (exploratory). It skips free-space
planning by itself because the policy's guess is already good there. One cheap check thus decides both where and when
to plan.

---

## 2. Task and evaluation protocol

- **Environment:** OGBench `visual-cube-single-v0`: a UR5e-style arm with a gripper and one cube.
  - Observations are 64×64 RGB images. Actions are 5-d (end-effector x, y, z, yaw and gripper), in [−1, 1].
  - 5 official evaluation tasks. Each gives a goal image of the cube at a target pose; success means the cube is
    within the target tolerance.
  - Episodes are capped at 200 steps here; the controller usually finishes in 70–100.
- **Data:** `visual-cube-single-play-v0`: 1,000 play trajectories, about 1M frames, unlabelled play (not task
  demonstrations). All models are trained on it.
- **Episodes:** 20 per task per "block", so a block is 100 episodes and a row is usually 3 blocks (300 episodes).
  Episode seed = task × 1000 + episode index, identical across configurations, so all comparisons are **paired**.

| Block start indices | Role |
|---|---|
| 0, 40, 60 | test |
| 20 | calibration only: fitting detectors (never used for reporting) |
| 80, 100, 120 | fresh: never used for any choice |
| 140, 160, 180 | untouched: reserved for pre-registered tests (used by two of them, and later as extra test blocks) |
| 200–379 | new: added later, each block run only after its hypotheses were written down |

- **Statistics:**
  - "a vs b" in tables = the number of episodes only *a* solved vs only *b* solved (discordant pairs).
  - p-values are two-sided exact McNemar tests.
  - Confidence intervals are 95% bootstrap intervals on the paired difference.
- **Pre-registration:** hypotheses for the confirmatory runs were written into the job files (`own_lewm/jobs_cuda*.txt`,
  header comments) before the runs. Exploratory results are labelled as such.
- **Hardware:** RTX 4090 pods (RunPod). Deterministic CUDA settings; the world model and policies run in fp32.
- **Integrity check:** an independent agent, not told the conclusions, reviewed the controller code. It found no
  simulator, expert or oracle information reaching any decision in the camera-only configurations, and no pairing
  bugs. (The simulator state is read only to label phases for analysis and to train detectors on calibration
  episodes.)

---

## 3. The system

### 3.1 Components

| | LeWM world model | Image policy (GCBC) | Flow waypoint model |
|---|---|---|---|
| **Role** | predicts the next latent given actions; used to score candidate action chunks | proposes a 5-action chunk | proposes the next latent subgoals |
| **Input** | trained on 3-frame contexts (5 steps apart) + a 25-d action block per frame; **at test time the controller predicts from the current latent only** (`--wm-history 1`, in-distribution because the predictor is causal; a 3-frame variant changed nothing) | current image + goal image (channel-stacked) | last 3 LeWM latents (t, t−5, t−10) + goal latent |
| **Output** | 192-d latent of the frame 5 steps later; rolled out for planning | 5 actions (one "chunk", 5 sim steps) | 2 waypoint latents, 5 and 10 steps ahead |
| **Architecture** | ViT-tiny encoder (patch 8) + 6-layer autoregressive predictor, about 15M params ([LeWM](https://arxiv.org/abs/2603.19312)) | IMPALA-small CNN + MLP (512×3), 1.91M params (OGBench's GCBC baseline) | 4-layer AdaLN transformer, width 512, about 19M params, on frozen LeWM latents |
| **Training** | MSE on the next latent + 0.09 × SIGReg; AdamW lr 5e-5, batch 128, 88 epochs (~9 h, L40S) | MSE on z-scored actions; hindsight goals from the same trajectory's future; Adam lr 3e-4, batch 256, 500k steps, random-shift augmentation | rectified flow matching; AdamW lr 3e-4 → 3e-5, batch 1024, 100k steps, EMA; sampled with 16 Euler steps |
| **Who built it** | Eric | Eric | Eric (architecture); the 50-step goal window is ours (section 5.2) |

### 3.2 One decision step (every 5 simulator steps)

The controller replans every 5 actions (a "replan"; about 15–25 per episode). At each replan:

1. **Encode** the current image with the LeWM encoder → latent z_t (192-d).
2. **Waypoint:** sample the flow model 32 times (16 Euler steps each), conditioned on the last 3 latents and the
   encoded goal image, and **average the samples** → waypoint w (the latent 5 steps ahead).
3. **Guess:** the image policy outputs a chunk a₀ from (current image, goal image).
4. **Where to plan, the free-space detector:** p_free = σ(logistic regression on z_t). If p_free > 0.5, the hand is in
   free space: **execute a₀, no planning** (the "hand-off").
5. **When to plan, the score gate** (only on replans that reach this step): one world-model call predicts the latent
   after a₀; the guess cost is c₀ = ‖ẑ(a₀) − w‖². If c₀ ≤ τ, **execute a₀**; otherwise run CEM.
6. **CEM** (K = 10 iterations):
   - Each iteration samples 300 candidate chunks. 200 are a₀ + N(0, 0.3²) in z-scored action space (one is a₀
     exactly); the other 100 come from the current CEM distribution, initialised N(0, 1). All are clamped to the
     action bounds.
   - Each candidate is scored by rolling it through the world model: cost = ‖ẑ − w‖².
   - The 30 best (elites) refit the mean and std. After K iterations, the best candidate of the last iteration is
     executed.
7. **Gripper fix while holding:** if the held detector fires (p_held = σ(logistic regression on z_t) > 0.5), CEM does
   not search the gripper dimension. It copies the policy's gripper command, so the search cannot "optimise" the
   gripper open and drop the cube.
8. Execute the 5 actions, then go to 1.

Steps 4 and 5 are the two compute decisions. Without them (planning everywhere) every replan runs CEM.

### 3.3 The two learned decisions in detail

**Phase detectors** (`train_lost_clf.py`; files `own_lewm/results/compute_cuda/held_clf_m32.pt`, `free_clf_m32.pt`):
- **Labels:** taken from the simulator on **calibration episodes 20–39 only**.
  - *held* = the cube is more than 1 cm above its resting height;
  - *free* = not held and the end effector more than 5 cm from the cube;
  - *near* = everything else.
- **Features:** the 192-d LeWM latent of the current image, standardised. L2-regularised logistic regression (LBFGS).
- **Training data:** replans from one calibration run (fixed K=10, 32 averaged flow samples).
- **Held-out accuracy** (25% of calibration episodes held out by episode; the deployed detectors are then refit on
  all calibration data):
  - held detector AUROC **0.996**;
  - free detector AUROC **0.985**, firing falsely on 4.2% of non-free replans and missing 11.5% of free ones.
- At test time they see only the camera latent: the controller is **camera-only**.

**Score gate** (`--cem-gate cost --cem-gate-thresh τ` in `closed_loop_budget.py`):
- **Cost of the check:** one predictor call (vs 300 per CEM iteration, 3,000 for K = 10). No training, no extra
  network: it reuses the world model and cost the planner already has.
- **Threshold τ:** fixed in advance from the guess-cost distribution logged on earlier episodes (200–259) with the
  always-plan controller: q25 / q50 / q75 = **6.65 / 66.1 / 274.7**. These make the gate plan on roughly 75 / 50 / 25%
  of the replans where it is asked.
- **Matched-compute control:** a random gate that plans with probability p, at the same planning rate.

### 3.4 What "compute" means here

- **Reported compute = CEM iterations** (per decision and per episode). One iteration is 300 world-model predictions.
- **Not counted:**
  - the gate's single predictor call;
  - the flow model's 32 samples × 16 Euler steps per replan;
  - one policy forward pass per replan.
- **Wall-clock** on an RTX 4090:
  - a decision without CEM takes about 0.10 s, dominated by the 32 flow samples;
  - a decision with CEM (K=10) takes about 0.23 s.
  - So the gate's halving of CEM iterations saves about 10% of total decision time per episode (3.66 → 3.31 s). Most
    of the remaining time is the waypoint sampler, which could be cut separately (fewer samples or Euler steps).
  - **State this in the report**; do not imply a 2× wall-clock speed-up.

---

## 4. Contributions and who did them

| Piece | Who | Status |
|---|---|---|
| LeWM training, image GCBC, flow waypoint model, the policy-proposes + CEM hierarchy, phase definitions and failure analysis | Eric | foundation |
| Waypoint sample averaging (1 → 32 samples) and the gripper fix | Shaurya | established (section 5.1) |
| Learned held/free phase detectors (camera-only) and the free-space hand-off | Shaurya | established; pre-registered on the final waypoints (+32 points, section 5.4) |
| Waypoint model trained on nearby goals (the largest gain) | Shaurya | established: the pre-registered test was goals within 100 vs Eric's model; 50 steps was then selected as the best of four windows and replicated on all blocks (section 5.2) |
| Training-free score gate for when to plan | Shaurya | confirmed on new episodes, pre-registered (section 5.5) |
| Second environment replication | Shaurya | negative so far: 0% on two cubes (section 5.9) |
| Report | Lovick | in progress |

---

## 5. Results (single cube unless stated)

### 5.1 Building the system (test episodes 0/40/60, 300 paired episodes)

Each row adds one change to the row above. Waypoints are learned throughout; "sim" means the simulator was read.

| Step | Success |
|---|---|
| Image policy alone, no planning | 14.0% |
| Eric's hierarchy: flow waypoints (1 sample), CEM K=10, policy proposals | 9.0% |
| + gripper fix (held phase from the simulator) | 12.7% |
| + average 8 flow samples per waypoint | 34.0% |
| + average 32 flow samples | 42.7% |
| held phase from the learned detector instead of the simulator (now camera-only) | 46.7% |
| + free-space hand-off (learned free detector) | 55.7% |
| + waypoint model trained on goals within 50 steps (section 5.2) | **89.0%** |
| + score gate, threshold 66.1 (section 5.5; new episodes 320–379, n.s. vs always planning) | 90.0% (at 53% of the CEM iterations) |

Notes:
- **Sample averaging** works because single flow samples are noisy; averaging 32 gives a stable waypoint. 32 vs 8
  samples, on the runs in this table: 66 vs 40 paired, p = 0.015. The pre-registered version used a second run: 63 vs
  42, p = 0.050, which fails a 3-test correction. Pooled over both runs (post hoc): +7.8, p = 0.002.
- **The learned held detector** is not worse than simulator state (+3.2 pooled, p = 0.30). So the system needs no
  privileged state at run time.
- **Robustness of the main configuration** (50-step waypoints + image policy + detectors, always planning where the
  detector allows):
  - 89.2% over 1,800 episodes (all 18 blocks);
  - three CEM seeds on episodes 200–259: 89.7 / 89.0 / 91.0% (89.9 ± 1.0).

### 5.2 The waypoint model's goal horizon: the biggest single gain

`train_waypoint_flow.py --goal-max N` draws the hindsight goal uniformly from the next N steps of the same trajectory,
instead of the whole remaining trajectory (about 1,000 steps). Nothing else changes. Controller: section 5.1's
camera-only controller with the hand-off.

| Waypoint model | Test | Fresh | Untouched | All 900 |
|---|---|---|---|---|
| Eric's checkpoint (goal anywhere) | 55.7% | 59.0% | 55.0% | 56.6% |
| Same script, goal anywhere (retrained control) | 52.0% | 49.3% | 54.0% | 51.8% |
| Goals within 200 | 72.0% | 69.7% | — | — |
| Goals within 100 (pre-registered on untouched) | 85.0% | 80.7% | **83.0%** | 82.9% |
| Goals within 100, second training seed | 81.7% | 79.0% | 78.0% | 79.6% |
| **Goals within 50** | **89.0%** | **89.0%** | **87.3%** | **88.4%** |
| Goals within 50, retrained (the saved checkpoint) | 89.3% | 88.0% | 88.0% | 88.4% |
| Goals within 25 | 84.7% | 86.7% | — | — |

- **Pre-registered test** (untouched episodes): goals within 100 vs Eric's checkpoint, 83.0% vs 55.0% (96 vs 12).
- **Three CEM seeds** (episodes 200–259): 50-step vs Eric's waypoints +33.0 points [29.2, 36.8].
- **Why it works: goal-blindness.**
  - Offline, Eric's waypoint model has the same prediction error with the true goal and with a random wrong goal (2.7
    vs 2.8 for goals 5–25 steps away). It ignores the goal.
  - The 50-step model is strongly goal-sensitive at near distances (1.9 vs 8.6).
  - In play data, what happens in the next 5 steps barely depends on a goal 500 steps away, so far-goal training
    teaches the model to ignore goals.
- **The task goal matters in closed loop**, even for Eric's waypoint model. On the fresh blocks with Eric's model:
  - giving the waypoint model another task's goal drops success to 0.3% (0 vs 176);
  - giving the policy a wrong goal costs only 6 points (p = 0.06).

  The waypoints carry the task. This does not contradict the goal-blindness above. Offline, the goal barely changes
  any single prediction, but a small per-step bias compounds over 20–40 replans. The 50-step model makes each step
  goal-sensitive.
- **Why a 50-step window fits:** the controller finishes in 70–100 steps. So the remaining distance to the goal is
  under about 50 steps for most of the episode, though not at the start.

### 5.3 Policy vs planning: what the planner adds

| Configuration | Success | Episodes |
|---|---|---|
| Image policy alone, task goal image (no waypoints, no planning) | 14.0% (test), 15.0% (test + fresh) | 300 / 600 |
| Full controller (50-step waypoints, detectors) but CEM never runs (policy chunk executed directly) | 15.0% | 200–259, 300 |
| **Full controller with CEM** | **89.7%** | same 300 |

Why the policy fails and where planning helps: the world-model cost of the policy's guess vs the waypoint, median per
decision (episodes 200–259):

| Phase | Guess cost | Cost of CEM's chosen chunk | How far CEM moved the chunk (z-scored) |
|---|---|---|---|
| Near the cube | 6.05 | 0.36 | 1.60 |
| **Holding the cube** | **206.8** | 4.09 | 2.60 |

- The policy reaches and grasps the cube: alone, it gets at least to the carry phase in 298 of 300 test episodes. But
  231 of those stall in the carry, because its guesses while carrying are far from where the waypoint says to go. It
  stalls or drops the cube mid-carry.
- CEM fixes exactly those guesses. **Planning is worth the most where the guess is worst.** This is what the score
  gate exploits.

### 5.4 Where to plan: the free-space detector (phase-based compute)

With Eric's original waypoints (32 samples, learned held detector, K = 10):

| | Plan everywhere | Free-space hand-off (plan only near and held) | Paired |
|---|---|---|---|
| Test (0/40/60) | 46.7% | **55.7%** (second run 57.7%) | 70 vs 43, p = 0.014 |
| Fresh (80/100/120) | 43.3% | **59.0%** (second run 56.7%) | 83 vs 36 and 72 vs 32; pooled +14.5, p < 0.001 |
| CEM iterations per decision | 10 | 6.2 | |

- The hand-off raises success and cuts CEM iterations by 30–40%.
- **The learned free detector matches the simulator's phase label** (58.3% vs 59.0% fresh, 47 vs 49).
- With expert (scripted) waypoints the hand-off also helps (+9.0 fresh, 60 vs 33). So it is not an artefact of
  learned waypoints.
- Why it helps is only partly explained. The policy alone almost always reaches and grasps the cube, while planning
  toward a waypoint sometimes fails before the grasp. That explains about a quarter of the gain; the rest is fewer
  carry stalls.

**With the final 50-step waypoints** (batch Y, `own_lewm/jobs_cudaY.txt`, pre-registered; 600 paired episodes,
blocks 320/340/360 and 0/40/60):

| Controller | Success | CEM iters / episode | Paired |
|---|---|---|---|
| Plan everywhere (K=10 at every replan) | 58.2% | 282 | |
| **Free-space hand-off, plan only near and held** | **89.8%** | **129** | **208 vs 18, p < 10⁻¹⁰, +31.6 [27.5, 35.7]** |

- **Pre-registered H1 supported, strongly:** the hand-off is better by 32 points while using **less than half the
  planning compute**. It replicates on both halves: 90.3% vs 59.0% (episodes 320–379), 89.3% vs 57.3% (test).
- **Planning in free space actively hurts.** Planning everywhere fails early:
  - 147 of its 251 failures never lift the cube (approach or grasp), vs 18 of 61 with the hand-off.
  - Searching toward a waypoint that barely moves in free space pulls the arm off the image policy's reach-and-grasp
    motion, which the policy does well on its own.
- So with the final waypoints, *where* to plan matters even more than with Eric's original ones (+32 here vs +9 to
  +16 there).

### 5.5 When to plan: the score gate (main adaptive-compute result)

**Exploratory run** (episodes 260–319, 300 episodes, threshold 66.1 fixed from episodes 200–259):

| Gate | Success | CEM iterations per decision |
|---|---|---|
| Always plan (where the detector allows) | 89.7% | 6.53 |
| **Score gate** (plans on 49%) | **92.0%** | **3.02** |
| Random gate p = 0.5 (plans on 50%) | 71.7% | 3.27 |

Score vs random: 74 vs 13, p < 10⁻¹⁰.

**Confirmatory run, pre-registered** (batch W, `own_lewm/jobs_cudaW.txt`; new episodes 320–379; 300 episodes per row;
thresholds from the q25/q50/q75 of episodes 200–259):

| Gate | Success | CEM iters / decision | CEM iters / episode | Paired |
|---|---|---|---|---|
| Always plan | 90.3% | 6.47 | 129 | |
| **Score gate, τ = 66.1 (q50)** | **90.0%** | **3.09** | **68** | **vs random p=0.5: 81 vs 17, p < 10⁻⁹, +21.3 [15.7, 27.3]**; vs always: 20 vs 21, p = 1.0, −0.3 [−4.3, 3.7] |
| Random gate, p = 0.5 | 68.7% | 3.20 | 89 | |
| Score gate, τ = 6.65 (q25) | 89.0% | 4.98 | 97 | vs random p=0.75: 35 vs 20, p = 0.058 |
| Random gate, p = 0.75 | 84.0% | 4.83 | 111 | |
| Score gate, τ = 274.7 (q75) | 81.7% | 1.90 | 46 | vs random p=0.25: 102 vs 15, p < 10⁻¹⁰ |
| Random gate, p = 0.25 | 52.7% | 1.58 | 50 | |
| Phase gate (plan only while the held detector fires) | 87.3% | 4.30 | 93 | vs always: 16 vs 25, p = 0.21 |

**Pre-registered hypotheses and outcomes:**
- **H1, score gate beats random at matched compute: supported.** +21.3 points.
- **H2, non-inferior to always-planning within 3 points with fewer iterations:**
  - the point estimate meets it: −0.3 points at 53% of the iterations;
  - the confidence interval does not: its lower bound, −4.3, is past the 3-point margin;
  - pooled with the exploratory run (post hoc, 600 episodes): 91.0% vs 90.0%, +1.0 [−2.0, 4.2], at 65 vs 130
    iterations per episode.
  - Report it as "matches always-planning at about half the CEM iterations (pooled CI within 3 points; the single
    pre-registered run's CI is wider)".

**Threshold sweep (exploratory; only the 50% comparison was pre-registered):** the score gate is ahead of the matched
random gate at every budget, by more as the budget shrinks:
- +5.0 points at 75% planning (not significant, p = 0.058);
- +21.3 at 50%;
- +29.0 at 25% (both p < 10⁻⁹). This is the success-vs-compute curve for a figure: x = CEM
iterations per episode, y = success, one line for score, one for random, plus the always-plan point.

**Where the gate spends compute** (replans planned / replans where planning was allowed, by the simulator's phase
label; analysis only):

| Phase | Always plan | Score gate τ = 66.1 | Random p = 0.5 |
|---|---|---|---|
| Free (detector misses) | 86 / 86 | 7 / 82 | 95 / 191 |
| Near the cube | 1045 / 1045 | **63 / 1152 (5%)** | 916 / 1780 (51%) |
| Holding the cube | 2728 / 2728 | **1982 / 2819 (70%)** | 1645 / 3352 (49%) |

- The gate learned, without being told, that guesses near the cube are fine and guesses while carrying are not. That
  matches the guess-cost table in section 5.3.
- The random gate skips half the carry decisions. Its failures are mostly mid-carry: 74 of its 94 failures end in the
  carry phase, vs 16 of 30 for the score gate.
- The **phase gate** ("plan only while held", exploratory) is the hand-written version of this. It is no better:
  87.3% vs 90.0%, 20 vs 28 paired, p = 0.31, not significant. It uses 37% more compute (93 vs 68 iterations per
  episode), because the score also skips the 30% of carry decisions where the guess is already good.

**How the two decisions combine, and the surprise** (batch Y, exploratory, episodes 320–379):

| Controller | Success | CEM iters / episode | Planned on (replans planned / total, by phase) |
|---|---|---|---|
| Plan everywhere | 59.0% | 281 | free 100%, near 100%, held 100% |
| Free detector + always plan | 90.3% | 129 | free: handed off, near 100%, held 100% |
| Free detector + score gate | 90.0% | 68 | free 9%*, near 5%, held 70% |
| **Score gate alone, no free detector** | **90.0%** | **68** | **free 0.1% (3 / 2273), near 4%, held 70%** |

\* Of the free-space replans the detector missed.

- **The score gate alone does the free detector's job.** In free space the image policy's guess already lands on the
  waypoint (median guess cost 0.6, vs 3.9 near the cube and 218 while holding), so the gate skips planning there on
  its own.
- With or without the detector, the gate gives the same success (90.0% vs 90.0%, 24 vs 24) and the same compute (68
  iterations per episode).
- Gate alone vs planning everywhere: 107 vs 14, p < 10⁻¹⁰, at a quarter of the CEM iterations.
- **One training-free check therefore decides both *where* and *when* to plan.** The learned free detector is only
  needed if you always plan. The **held detector is still needed** for the gripper fix.
- This was exploratory: the pre-registered test in batch Y was the hand-off vs planning everywhere. Treat it as a
  strong observation, replicated by nothing yet.
- Wall-clock on the same pod: 2.77 s of decision time per episode for the gate alone vs 4.25 s for planning everywhere.

### 5.6 The value of planning depends on guess quality

A useful framing sentence for the report: planning helps most when the policy's guesses are poor, and the gate's score
measures guess quality per decision.
- With the image policy's guesses, CEM adds about 75 points (15% → 90%), and choosing *when* to plan matters (+21
  points over random at the same budget).
- With better near-cube guesses (section 5.7's near-goal image policy), CEM still adds 23 points (71% → 94%).

### 5.7 Image-policy variants (exploratory; optional for the report)

Retraining the image policy on near goals, as for the waypoint model (`train_policy.py --goal-max 50`,
`--goal-mix p`):

| Image policy | Episodes | Alone | Full controller | Eric's policy, full controller, same episodes |
|---|---|---|---|---|
| Eric's (goal anywhere) | test + fresh (600) | 15.0% | 88.7% | — |
| Goals within 50 | test + fresh (600) | **70.3%** | 77.3% | 88.7% (worse: it grasps less reliably in free space, where it drives) |
| Mixed (half within 50, half anywhere) | 200–319 (600) | **73.5%** | 91.0% | 89.7% (47 vs 39, p = 0.45) |

- **Near-goal image policies are far better alone** (15% → 70–74%). A planner-free system at 74% is itself a useful
  data point.
- **Inside the full system they add little**, because planning already fixes the carry.
- **Best image-only system (exploratory):** Eric's policy drives in free space; near and while holding, a goals-
  within-50 policy, given the **dataset frame nearest to the waypoint** as its goal image, seeds CEM.
  - 94.3% (episodes 320–379) vs 90.3% for the standard controller (21 vs 9, p = 0.043).
  - Without CEM it drops to 71.3%: it still needs the planner.
  - Nearest-frame retrieval needs data covering the scene (a 200k-frame bank), so treat it as a diagnostic that near
    goal images help, not as a general method.

### 5.8 Earlier adaptive-compute findings (supporting; with Eric's original waypoints)

- **Compute plateau:** K = 3 is 13–15 points worse than K = 10; K = 20 / 30 add nothing reliable.
- **Disagreement gate:** K = 10 where the 32 flow samples disagree, else K = 3.
  - It beats random allocation at matched compute (test 68 vs 42, p = 0.017; fresh 66 vs 36, p = 0.004).
  - But it equals a privileged phase gate: disagreement is mostly a phase signal (above threshold on 3% of free-space
    replans, 63% near, 99% holding).
  - Worth reporting as a negative result: an uncertainty signal that reduces to phase. The score gate is better
    because it measures the *guess*, not the waypoint.
- **Planning two chunks ahead hurts** (−12 points, p < 0.001); one chunk to a 5-step waypoint is right for this
  planner.

### 5.9 Second environment (two cubes): negative so far

- **Environment:** OGBench `visual-cube-double` (two cubes, both must reach their targets; 500-step episodes).
- **Retrained from scratch** with the same recipes:
  - LeWM, capped at 4.5 h on one H100 (43 epochs instead of 88). Its validation prediction error fell steadily, far
    below the random-action baseline, so the world model itself trained normally.
  - Eric's image policy recipe and the mixed-goal policy;
  - waypoints with goals anywhere vs within 50.
- No expert waypoints exist for two cubes, so everything is learned.
- **Calibration result** (episodes 20–39, 50-step waypoints + image policy, K = 10, held phase from the simulator):
  - **0 of 100 episodes solved.** All ran to the 500-step limit.
  - The arm reached a cube in about half of them (furthest phase "grasp" in 49, "approach" in 51) but **never lifted
    one**.
  - So every calibration replan was labelled free space, and the held/free detectors could not be trained (one class
    only).
- **What this means for the pre-registered plan** (`own_lewm/jobs_cudaX.txt`): H2 (hand-off vs plan everywhere) and
  H3 (score gate vs random) cannot be tested meaningfully. Their detectors and thresholds are undefined in any useful
  sense.
- **Reduced run** (`own_lewm/jobs_cudaXr.txt`, written before any test episode), 300 test episodes each:
  - the image policy alone;
  - the mixed-goal policy alone;
  - planning everywhere with 50-step and with goal-anywhere waypoints (held phase from the simulator, a privileged
    upper bound for the gripper fix). This keeps H1.

  Results: PENDING; fill in from `own_lewm/results/compute/README.md` Update 10 when they land.
- **For the report:** state this as a limitation. The method's ingredients (an image policy that reliably grasps, a
  world model and waypoints that carry the task) do not transfer to two cubes at this data and training scale. OGBench
  reports low success for goal-conditioned BC on cube-double too (check the exact numbers in the OGBench paper before
  citing). Do not tune on test episodes to rescue it.

---

## 6. What is new and what is not (for the related-work section)

Citations were found by two independent literature searches and spot-checked on arXiv. Re-check the full texts before
final claims.

**Known (cite, do not claim):**
- **Subgoal hierarchies over frozen latent world models:** HWM (arXiv 2604.03208; Eric's inspiration), "Learning
  Goal-Conditioned Subgoals through Frozen Hierarchical World Models" (2610.26179; closest to our hierarchy; Cube
  70.4%), H-JEPA (2610.06805), HDFlow (2605.04525), HIQL (2307.11949), FF-JEPA (2606.09311), LEAP (1911.08453).
- **The world model and planner:** LeWM (2603.19312). CEM depth plateaus on LeWM: Zhang et al. 2026 (2610.28011).
- **Policy-proposes, model-refines:** a long line of work (e.g. TD-MPC-style policy-seeded planning). Our CEM seeds
  two thirds of the samples from the policy.
- **Near-goal hindsight training makes goal-conditioned BC use its goal:** Zhou, Dong, Kao 2026 (2610.09247; nearly
  the same effect for GCBC on OGBench). SuSIE (2310.10639) trains its low-level policy on near goals.
- **Plan only where the policy is weak:**
  - "When to Plan" (2607.16421), Fast-TD-MPC (2609.32591), AdaReP (2606.23079);
  - **Gao et al. 2026 (2610.37196):** a *learned* failure readout gates search. This is the closest precedent for the
    score gate.
- **Latent-distance scores are "informative but unreliable" for ranking actions:** Zhang & Li (2609.05461). This is a
  reason the score gate could misfire; we measure that it does not, here.
- **Real frames as subgoals:** SPTM (1803.00653), SoRB (1906.05253) (relevant to section 5.7's nearest-frame goals).

**Defensible claims (worded carefully):**
1. **A training-free gate for when to plan.**
   - It reuses the planner's own world model to check the policy's guess with one predictor call.
   - It matches always-planning at about half the CEM iterations.
   - It beats a matched random gate: pre-registered, +21 points at 50% planning; exploratory, ahead at all three
     budgets and significant at two.
   - It concentrates planning on the carry phase without being told.
   - Unlike Gao et al., it needs no learned predictor or failure labels.
2. **Where to plan matters, and the score answers it too.**
   - Planning at every step is much worse than handing free-space motion to the policy (58% vs 90%; pre-registered,
     600 episodes) and costs twice the compute.
   - A learned camera-only free detector fixes this. So does the score gate alone, with no detector (90.0%;
     exploratory).
   - A hand-written phase rule ("plan only while holding") is no better than the score (n.s.) and uses 37% more
     compute.
3. **Goal-blindness of subgoal generators trained on far goals, and the fix.**
   - The fix: train on goals within the distance the controller actually faces, which takes 57% to 88%.
   - Measured offline as true-goal vs wrong-goal error.
   - This extends Zhou et al. from policies to subgoal generators.
4. **Planning's value tracks guess quality, measured per decision:** guess cost 6 near the cube vs 207 while carrying.
   CEM rescues the carry (15% → 90%).
5. **Negative results:**
   - the disagreement gate reduces to phase;
   - a better image policy alone (70–74%) does not make the full system better;
   - planning two chunks ahead hurts.

**Do not claim:** a new architecture, a new world model, or state-of-the-art on OGBench. Our protocol (official
200-step tasks from pixels, unlabelled play data) is harder than LeWM's 50-step near-goal Cube protocol, so numbers are
not directly comparable with papers using that protocol.

---

## 7. Caveats (put these in the report)

- **One task family.** The two-cube replication failed at the system level (0% at calibration, section 5.9), so every
  positive result here is on single-cube pick-and-place only.
- **One CEM seed per row** except section 5.1's robustness numbers (three seeds) and the repeated main configuration
  (1,800 episodes). A repeat of the same configuration moves by about ±2–4 points; paired tests account for this.
- **Paired seeds are not exact repeats.** OGBench takes two unseeded random actions before rendering the goal image,
  so goal images differ slightly between runs of the same seed. This adds noise to paired tests but does not bias
  them.
- **Compute is CEM iterations, not wall-clock.** Wall-clock is dominated by the 32-sample waypoint model; the gate
  saves about 10% of decision time per episode (section 3.4).
- **The gate's non-inferiority to always-planning** is shown on the pooled 600 episodes (post hoc), not by the single
  pre-registered run's CI.
- **Detectors and thresholds** were fitted on calibration episodes and earlier episodes, never on the episodes they
  are reported on.
- **The image policies see the task goal image, not the waypoint.** Section 5.7 shows that feeding near goal images
  helps. A generated near-goal image (SuSIE-style) or a policy that takes the latent waypoint is the general version,
  and is future work.
- **The latent policy is set aside, not hidden.** If a reviewer or TA asks "why not a latent policy?", the answer and
  the numbers are in `SIDE_RESULTS_latent_policy.md`.

---

## 8. Suggested report structure and figures

1. **Introduction:** fast-but-unreliable policies vs reliable-but-expensive planning; long horizons from pixels.
2. **Background:** LeWM, CEM, goal-conditioned BC, flow matching.
3. **Method:**
   - 3.1 hierarchy (waypoints, policy proposals, CEM), with the per-step diagram from section 3.2;
   - 3.2 near-goal waypoint training;
   - 3.3 phase detectors (where);
   - 3.4 score gate (when).
4. **Experiments:**
   - 4.1 protocol (section 2);
   - 4.2 building the system (table 5.1, as a bar chart);
   - 4.3 goal horizon (table 5.2; line plot of success vs goal window: anywhere / 200 / 100 / 50 / 25);
   - 4.4 policy vs planning (section 5.3 tables);
   - 4.5 where to plan (section 5.4);
   - 4.6 when to plan: success vs CEM iterations per episode, score vs random at three budgets plus always-plan
     (section 5.5), and the phase table;
   - 4.7 second environment.
5. **Discussion:** planning value vs guess quality; negative results; wall-clock.
6. **Limitations and future work:** one environment family; wall-clock dominated by the waypoint sampler; generated
   near-goal images; continuous K from the score instead of 0/10.

Existing figures you can reuse or regenerate (`own_lewm/results/compute_cuda/`):
- `fig_goalmax.png` (goal horizon);
- `fig_flow_gates.png` (earlier gates);
- `fig_cuda_results.png`;
- `fig_deploy.png`.

Videos and frames from the earlier guide are in `own_lewm/results/guide_media/`. A success-vs-compute figure for the
score gate does not exist yet; make it from the numbers in section 5.5.

---

## 9. Reproducing and finding things

| What | Where |
|---|---|
| Controller (all decisions, CEM, gates, detectors) | `own_lewm/closed_loop_budget.py` (current md5 c3d60ab3…; batch T ran on 1e54ee17, batch W on 4bc7914a; later changes only added options, which are off by default) |
| Waypoint model training (`--goal-max`) | `own_lewm/train_waypoint_flow.py` |
| Image policy training (`--goal-max`, `--goal-mix`) | `own_lewm/train_policy.py` |
| Detector training | `own_lewm/train_lost_clf.py` |
| Job files with pre-registration headers | `own_lewm/jobs_cudaT.txt` (exploratory gate), `jobs_cudaW.txt` (confirmatory gate), `jobs_cudaY.txt` (where to plan), `jobs_cudaX.txt` (second environment, planned) and `jobs_cudaXr.txt` (second environment, reduced after calibration) |
| Pod runner | `own_lewm/run_pod.sh`, `run_podX.sh` |
| Per-episode results, every configuration | `own_lewm/results/compute_cuda/compact_cuda.json` (format in `export_compact.py`) |
| Long-form results log | `own_lewm/results/compute/README.md` |

**Configuration names** in `compact_cuda.json`:
- `flowg50rtpixfree10m32`: the main controller (always plan where the detector allows);
- `ericgate66`, `ericgate7`, `ericgate275`: score gates;
- `ericgaterand50`, `ericgaterand75`, `ericgaterand25`: random gates;
- `ericgateheld`: phase gate;
- `flowg50rtnocempixfree10m32`: no CEM;
- `fixed0`: Eric's image policy alone (`policy_chunk5.pt`);
- `pol0alone` (a retrained goal-anywhere control), `pol50alone`, `mixalone`: other image policies alone;
- `imgsplit`, `imgsplitnocem`: section 5.7;
- `flowpixfree10m32`: Eric's waypoints + hand-off;
- `yplanall`: plan everywhere (batch Y);
- `yplanallgate66`: score gate with no free detector;
- `ygcbcalone`: Eric's policy alone on 320–379.

**Checkpoints** (`ckpt/own_lewm/`, next to the repo on Shaurya's machine; to be uploaded to HF `ericjkge/ogb-cube`):
- LeWM, Eric's image policy and Eric's waypoint model: already on HF (`lewm.pt`, `policy_chunk5.pt`,
  `waypoint_flow.pt`);
- `waypoint_flow_g50.pt` (md5 6b9954fc…): the 50-step waypoint model;
- `policy_chunk5_g50.pt` (ec744097…) and `policy_chunk5_mix50.pt` (d884229a…): near-goal and mixed image policies;
- `held_clf_m32.pt`, `free_clf_m32.pt`: the detectors (also in `own_lewm/results/compute_cuda/`).

**Example command** (the score gate on one block; add `--cem-gate random --cem-gate-p 0.5` for the control):

```bash
python closed_loop_budget.py --lewm ckpt/lewm.pt --gcbc ckpt/policy_chunk5.pt --episodes 20 --first-ep 320 \
  --device cuda --seed-per-episode --deterministic --rule lost_learned --lost-clf results/compute_cuda/free_clf_m32.pt \
  --iters 10 --policy-gripper held --held-from learned --held-clf results/compute_cuda/held_clf_m32.pt \
  --waypoints flow --flow-samples 32 --flow ckpt/waypoint_flow_g50.pt --cem-gate cost --cem-gate-thresh 66.1 \
  --out cl_gate66_ep320-339.json
```

**What is pushed to git:** this brief, the side file, and pointers in `README.md` and `RESULTS_FOR_ERIC.md`. The
code, job files, `compact_cuda.json` and checkpoints are still local on Shaurya's machine; ask him to push or upload
them if the report needs to re-run anything.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| Chunk / block | 5 consecutive actions, executed open-loop |
| Replan / decision | the point every 5 steps where the controller chooses the next chunk |
| Waypoint | a latent (world-model) state the flow model proposes for 5 steps ahead |
| Guess / proposal / prior | the image policy's chunk at a replan; seeds CEM, or is executed directly |
| CEM, K | cross-entropy method; K = iterations (each 300 candidates, 30 elites) |
| Guess cost c₀ | ‖predicted latent after the guess − waypoint‖², from one world-model call |
| Free / near / held | hand away from the cube / within 5 cm of it / cube lifted more than 1 cm |
| Hand-off | in free space, execute the policy's chunk without planning |
| Gripper fix | while holding, CEM keeps the policy's gripper command instead of searching it |
| Score gate | plan only if c₀ > τ |
| Random gate | plan with probability p (matched-compute control) |
| Phase gate | plan only while the held detector fires |
| Camera-only | no simulator state at run time; detectors replace it |
