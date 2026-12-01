# Final report brief: image policy + learned waypoints + a score gate that decides when to plan

**Read this first.** This is the single source for the final project report (MIT 6.4212) and for any write-up built from
it. It was written for Lovick (and his agent), who is writing the report. It covers what the system is, every result the
report should use, how each was measured, what is and is not new, and the caveats.

- **Scope (agreed with Eric and Shaurya, 2026-11-30):** the report is about an **image policy** combined with a
  **world-model planner**, with **learned waypoints** making planning tractable. Planning compute is made adaptive
  by one mechanism, the **score gate**. There are no detectors or classifiers: CEM never changes the gripper, it
  always copies the policy's gripper command.
  - At each decision, the world model predicts where the policy's proposed action would land.
  - If that is close enough to the waypoint, the action is executed as is; otherwise the planner searches.
  - This single check decides both *where* in the task planning is needed and *when*.
- **Set aside:** a latent-space policy (an inverse-dynamics MLP on world-model latents) reached higher success (about
  97%), but it is close to existing work and complicates the story. It is documented separately in
  [`side_latent_policy/SIDE_RESULTS_latent_policy.md`](side_latent_policy/SIDE_RESULTS_latent_policy.md). **Do not use it in the main report.** No number
  below uses it.
- **Headline (pre-registered, batch Z, 300 new episodes):**
  - score gate 90.3%;
  - random gate at the same planning rate 43.7%;
  - planning at every decision 28.0%, at 5.5× the gate's CEM iterations.
- **Strong baselines and a second CEM seed (pre-registered, batch Z2, same 300 episodes, section 5.1):**
  - the gate matches a rule that plans only while the simulator says the cube is held (90.3% vs 91.3%, n.s.) with 28%
    fewer CEM iterations and without seeing the phase;
  - it beats a rule that plans near the cube or while held (80.7%) by 9.7 points;
  - with a second CEM seed: gate 89.7% vs random gate 39.0%.
- **Second environment (two cubes):** negative. Best 8% (a policy alone); planning everywhere 0–3% (section 5.8).
- **Analysis-ready data:** [`report_data/`](report_data/) has every episode of every run as CSV, each number in
  section 5's tables recomputed from the episodes (`brief_tables.csv`), and the paired tests (`paired_tests.csv`).
- **Long-form record:** `own_lewm/results/compute/README.md` (Updates 1–11) has every run and test in detail. This brief
  is self-contained; the README is for checking.

---

## 1. The story in one paragraph

Learned policies are fast but unreliable. A planner that searches with a learned world model is more reliable but
expensive, and it cannot plan far ahead. We combine the two on long-horizon, pixel-based cube pick-and-place
(OGBench `visual-cube-single`):
- A **flow-matching waypoint model** proposes a latent subgoal 5 steps ahead, so the planner only plans 5 steps at a
  time (the hierarchy).
- An **image goal-conditioned policy** proposes an action chunk.
- **CEM in the LeWM world model's latent space** refines the chunk toward the waypoint.

Training the waypoint model on **nearby goals** (within 50 steps) instead of the whole trajectory is the biggest
single gain: 57% → 88%. Far-goal training makes the generator ignore its goal.

The key compute finding is that **planning everywhere is both expensive and harmful**:
- planning at every decision scores **58%**;
- the policy's guesses are already good while the hand moves through free space and near the cube, and bad mainly
  while carrying it.

The **score gate** exploits this. It spends one world-model call to check whether the policy's own guess already
reaches the waypoint, and runs CEM only if it does not. With no training and no extra network, it:
- reaches **90%** while planning on about a third of decisions;
- plans on about 1% of free-space decisions, 4% near the cube and 70% while carrying, without being told about phases;
- on 300 new, pre-registered episodes:
  - beats a random gate with the same planning rate by **47 points** (90.3% vs 43.7%);
  - beats planning at every decision by **62 points** (vs 28.0%), using 18% of its CEM iterations.

---

## 2. Task and evaluation protocol

- **Environment:** OGBench `visual-cube-single-v0`: a UR5e-style arm with a gripper and one cube.
  - Observations are 64×64 RGB images. Actions are 5-d (end-effector x, y, z, yaw and gripper), in [−1, 1].
  - 5 official evaluation tasks. Each gives a goal image of the cube at a target pose; success means the cube is
    within the target tolerance.
  - Episodes are capped at 200 steps; the controller usually finishes in 70–100.
- **Data:** `visual-cube-single-play-v0`: 1,000 play trajectories, about 1M frames, unlabelled play (not task
  demonstrations). All models are trained on it.
- **Episodes:** 20 per task per "block", so a block is 100 episodes and a row is usually 3 blocks (300 episodes).
  Episode seed = task × 1000 + episode index, identical across configurations, so all comparisons are **paired**.

| Block start indices | Role |
|---|---|
| 0, 40, 60 | test |
| 20 | calibration only (never used for reporting) |
| 80, 100, 120 | fresh: never used for any choice |
| 140, 160, 180 | untouched: reserved for pre-registered tests (used by two of them, and later as extra test blocks) |
| 200–439 | new: added later, each block run only after its hypotheses were written down |

- **Statistics:**
  - "a vs b" in tables = the number of episodes only *a* solved vs only *b* solved (discordant pairs).
  - p-values are two-sided exact McNemar tests.
  - Confidence intervals are 95% bootstrap intervals on the paired difference.
- **Pre-registration:** hypotheses for the confirmatory runs were written into the job files (`own_lewm/jobs_cuda*.txt`,
  header comments) before the runs. Exploratory results are labelled as such.
- **Hardware:** RTX 4090 pods (RunPod). Deterministic CUDA settings; the world model and policies run in fp32.
- **Integrity check:** an independent agent, not told the conclusions, reviewed the controller code. It found no
  simulator, expert or oracle information reaching any decision in the camera-only configurations, and no pairing
  bugs. The simulator state is read only to label phases for analysis.

---

## 3. The system

### 3.1 Components

| | LeWM world model | Image policy (GCBC) | Flow waypoint model |
|---|---|---|---|
| **Role** | predicts the next latent given actions; scores candidate action chunks; the score gate's check | proposes a 5-action chunk | proposes the next latent subgoal |
| **Input** | trained on 3-frame contexts (5 steps apart) + a 25-d action block per frame; **at test time the controller predicts from the current latent only** (in-distribution because the predictor is causal; a 3-frame variant changed nothing) | current image + goal image (channel-stacked) | last 3 LeWM latents (t, t−5, t−10) + goal latent |
| **Output** | 192-d latent of the frame 5 steps later | 5 actions (one "chunk", 5 sim steps) | 2 waypoint latents, 5 and 10 steps ahead (the controller uses the first) |
| **Architecture** | ViT-tiny encoder (patch 8) + 6-layer autoregressive predictor, about 15M params ([LeWM](https://arxiv.org/abs/2603.19312)) | IMPALA-small CNN + MLP (512×3), 1.91M params (OGBench's GCBC baseline) | 4-layer AdaLN transformer, width 512, about 19M params, on frozen LeWM latents |
| **Training** | MSE on the next latent + 0.09 × SIGReg; AdamW lr 5e-5, batch 128, 88 epochs (~9 h, L40S) | MSE on z-scored actions; hindsight goals from the same trajectory's future; Adam lr 3e-4, batch 256, 500k steps, random-shift augmentation | rectified flow matching; AdamW lr 3e-4 → 3e-5, batch 1024, 100k steps, EMA; **goals within 50 steps** (section 5.3); sampled with 16 Euler steps |
| **Who built it** | Eric | Eric | Eric (architecture); the 50-step goal window is Shaurya's |

### 3.2 One decision step (every 5 simulator steps)

The controller decides every 5 actions (a "decision"; about 15–30 per episode). At each decision:

1. **Encode** the current image with the LeWM encoder → latent z_t (192-d).
2. **Waypoint:** sample the flow model 32 times (16 Euler steps each), conditioned on the last 3 latents and the
   encoded goal image, and **average the samples** → waypoint w (the latent 5 steps ahead).
3. **Guess:** the image policy outputs a chunk a₀ from (current image, goal image).
4. **Score gate:** one world-model call predicts the latent after executing a₀; the guess cost is
   c₀ = ‖ẑ(a₀) − w‖².
   - If c₀ ≤ τ, **execute a₀**. No planning.
   - Otherwise run CEM (step 5).
5. **CEM** (K = 10 iterations):
   - Each iteration samples 300 candidate chunks. 200 are a₀ + N(0, 0.3²) in z-scored action space (one is a₀
     exactly); the other 100 come from the current CEM distribution, initialised N(0, 1). All are clamped to the
     action bounds.
   - **Gripper:** every candidate copies the policy's gripper command, so CEM searches only the arm motion
     (`--policy-gripper always`). If CEM also searched the gripper, it could "optimise" the gripper open mid-carry and
     drop the cube.
   - Each candidate is scored by rolling it through the world model: cost = ‖ẑ − w‖².
   - The 30 best (elites) refit the mean and std. After K iterations, the best candidate of the last iteration is
     executed.
6. Execute the 5 actions, then go to 1.

Without step 4, every decision runs CEM ("plan everywhere").

### 3.3 The score gate in detail

- **What it measures:** not how far the robot is from the waypoint, but how far the **policy's proposed action is
  predicted to land** from it. A small cost means "the policy already does what the waypoint asks".
- **Cost of the check:** one predictor call, vs 300 per CEM iteration (3,000 for K = 10). No training, no extra
  network: it reuses the world model and cost the planner already has.
- **Threshold τ = 66.1:** fixed in advance as the median guess cost logged on earlier episodes (200–259) with the
  always-plan controller. The 25th and 75th percentiles (6.65 and 274.7) were used for a sweep.
- **Matched-compute control:** a random gate that runs CEM with probability p, at the same planning rate.
- **Code:** `--cem-gate cost --cem-gate-thresh 66.1` in `own_lewm/closed_loop_budget.py`; random control
  `--cem-gate random --cem-gate-p p`.

### 3.4 What "compute" means here

- **Reported compute = CEM iterations** (per decision and per episode). One iteration is 300 world-model predictions.
- **Not counted:**
  - the gate's single predictor call;
  - the flow model's 32 samples × 16 Euler steps per decision;
  - one policy forward pass per decision.
- **Wall-clock** on an RTX 4090:
  - a decision without CEM takes about 0.10 s, dominated by the 32 flow samples;
  - a decision with CEM (K = 10) takes about 0.23 s.
  - Gate vs planning everywhere, same pod: 2.77 vs 4.25 s of decision time per episode (−35%).
  - **State this in the report**; the saving in CEM iterations (4×) is much larger than the wall-clock saving,
    because the waypoint sampler dominates. It could be cut separately (fewer samples or Euler steps).

### 3.5 Note on earlier controller versions (for transparency; keep it short in the report)

Earlier versions of the controller had two small logistic regressions on the image latent. Several results in
sections 5.1 (batch Y), 5.2, 5.3, 5.5 and 5.6 were measured with one or both in place; the tables say so where it
matters.
- A **free-space detector** skipped planning while the hand moved through free space. Batch Y showed it is redundant
  once the score gate is on: same success (90.0% vs 90.0%, 24 vs 24 paired) and the same CEM iterations.
- A **held detector** ("is the cube in the gripper?") made CEM copy the policy's gripper only while the cube was held.
  Batch Z showed it is redundant once the score gate is on: copying the gripper on every decision gives the same
  90.3% (18 vs 18 paired).
- **The final method has neither.** The gate finds the phases by itself.
- Details are in the long-form README (Updates 4, 9 and 10) if anyone asks.

---

## 4. Contributions and who did them

| Piece | Who | Status |
|---|---|---|
| LeWM training, image GCBC, flow waypoint model, the policy-proposes + CEM hierarchy, phase definitions and failure analysis | Eric | foundation |
| Waypoint sample averaging (1 → 32 samples) and the gripper fix | Shaurya | established (section 5.5) |
| Waypoint model trained on nearby goals (the largest gain) | Shaurya | established: the pre-registered test was goals within 100 vs Eric's model; 50 steps was then selected as the best of four windows and replicated on all blocks (section 5.3) |
| The score gate: when (and where) to plan | Shaurya | pre-registered twice: vs random +21 (batch W) and +47 (batch Z); vs plan everywhere +62 (batch Z) |
| Second environment replication | Shaurya | negative: at most 8% on two cubes, and planning does not help there (section 5.8) |
| Report | Lovick | in progress |

---

## 5. Results (single cube unless stated)

### 5.1 Main result: the score gate vs planning everywhere

**Batch Y** (episodes 320–379, 300 paired episodes, 50-step waypoints, K = 10; exploratory for this comparison):

| Controller | Success | CEM iters / episode | Decisions planned, by phase (analysis only) |
|---|---|---|---|
| Plan at every decision | 59.0% | 281 | free 100%, near 100%, carrying 100% |
| **Score gate, τ = 66.1** | **90.0%** | **68** | **free 0.1% (3 of 2,273), near 4%, carrying 70%** |

- Score gate vs planning everywhere: **107 vs 14 paired, p < 10⁻¹⁰**, at a quarter of the CEM iterations.
- On the test blocks 0/40/60, planning everywhere scores 57.3% (a second 300 episodes); over 600 episodes, 58.2%.
- **Planning everywhere is harmful, not just expensive.** 147 of its 251 failures (600 episodes) never lift the cube.
  Searching toward a waypoint that barely moves in free space pulls the arm off the policy's reach-and-grasp motion,
  which the policy does well on its own.
- **The gate finds the phases by itself.** Median guess cost is 0.6 in free space, 3.9 near the cube and 218 while
  carrying. With τ = 66.1 it skips nearly all free-space and near-cube decisions and plans on most carry decisions.
- Both runs used the earlier held-detector gripper rule (section 3.5). Batch Z repeats the comparison with the final
  method, which has no detectors.

**Batch Z: the pre-registered confirmation** (`own_lewm/jobs_cudaZ.txt`; new episodes 380–439, never used before;
300 paired episodes per row; τ = 66.1 and the random p = 0.32 both fixed beforehand from batch Y):
- Every row copies the policy's gripper on every decision and uses no detectors: this is the final method.

| Controller | Success | CEM iters / episode | Share of decisions planned (free / near / carrying) | Paired |
|---|---|---|---|---|
| **Score gate** | **90.3%** | **65** | 31% (1% / 4% / 69%) | |
| Random gate, same planning rate | 43.7% | 105 | 32% (32% / 30% / 32%) | **gate vs random: 144 vs 4, p < 10⁻³⁶, +46.7 [40.7, 52.7]** |
| Plan at every decision | 28.0% | 356 | 100% | **gate vs plan everywhere: 196 vs 9, p < 10⁻⁴⁶, +62.3 [56.0, 68.7]** |

- **H1 (gate beats random at matched compute): supported.** The two gates plan on the same share of decisions (31.3%
  vs 31.6%), so the 47-point gap is entirely about *which* decisions get planned.
- **H2 (gate beats planning everywhere): supported**, with 18% of the CEM iterations.
- Wall-clock decision time per episode on the same pod: gate 2.7 s, random 3.0 s, plan everywhere 5.6 s.
- **Where the failures are:**
  - Planning everywhere mostly fails before lifting the cube (175 of 216 failures at approach or grasp).
  - The random gate fails all over, mostly mid-carry (106 of 169).
  - The gate's 29 failures are mostly late carry drops.
- **Planning everywhere is sensitive to the gripper rule; the gate is not.** Planning everywhere scored 58–59% in
  batch Y, where CEM could also search the gripper except while the cube was held, vs 28.0% here. The gate rarely plans
  during the grasp, so the rule does not matter for it: a run with batch Y's rule gave the same 90.3% (18 vs 18).

**Batch Z2: strong baselines, a second CEM seed and the waypoint × gate 2×2** (`own_lewm/jobs_cudaZ2.txt`,
pre-registered 2026-12-01, commit `bef71f4`). It uses the same episodes 380–439 as batch Z, so every row is paired with
batch Z's rows, and the same final-method settings: gripper always copied from the policy, K = 10, 32 waypoint samples.
The two privileged rows read the phase from the simulator, which the gate never sees; they are upper-bound baselines,
not deployable methods.

| Controller | Success [95% CI] | CEM iters / episode | Paired vs the score gate (batch Z, 90.3%) |
|---|---|---|---|
| **Score gate** (batch Z) | **90.3%** [86.5, 93.2] | **65** | |
| Score gate, second CEM seed | 89.7% [85.7, 92.6] | 62 | 15 vs 17, p = 0.86, −0.7 [−4.3, 3.0] |
| Privileged: plan only while the cube is held | 91.3% [87.6, 94.0] | 90 | 17 vs 14, p = 0.72, +1.0 [−2.7, 4.7] |
| Privileged: plan near the cube or while held | 80.7% [75.8, 84.7] | 146 | 17 vs 46, p = 0.0003, −9.7 [−14.7, −4.7] |
| Random gate p = 0.32, second CEM seed | 39.0% [33.7, 44.6] | 106 | 4 vs 158 |
| Image policy alone (no waypoints, no CEM) | 16.7% [12.9, 21.3] | 0 | 1 vs 222 |
| Eric's waypoints (goal anywhere) + score gate | 50.0% [44.4, 55.6] | 70 | 8 vs 129, p < 10⁻²⁸, −40.3 [−46.3, −34.0] |
| Eric's waypoints + plan at every decision | 33.0% [27.9, 38.5] | 350 | 3 vs 175 |

"a vs b" counts episodes only that row solves vs only the score gate solves. Differences are row minus gate, with 95%
paired bootstrap CIs.

- **H3, the gate is within 3 points of each privileged rule with fewer CEM iterations: supported on the point
  estimates, and the CI is only partly inside the margin.**
  - Against "plan only while held", the gate is 1.0 point lower at 72% of the CEM iterations. The CI's lower end
    (−4.7 from the gate's side) is past the 3-point margin, so report it as "matches", not as a non-inferiority proof.
    The same comparison with the second gate seed gives 15 vs 20, p = 0.50, −1.7 [−5.3, 2.0].
  - Against "plan near or held" the gate is better: +9.7 points with 44% of the iterations.
  - **Planning near the cube hurts even with a perfect phase signal** (91.3% → 80.7% when near-cube decisions are
    added). This is why the gate's near-cube skipping matters: it plans on 4% of them.
- **H4, the gate beats the random gate with a second CEM seed: supported.** 89.7% vs 39.0%, 158 vs 6,
  p < 10⁻³⁸, +50.7 [44.7, 56.7].
- **Seed-to-seed spread:** the gate moves by 0.7 points between CEM seeds (90.3 → 89.7), and the random gate by 4.7
  (43.7 → 39.0, p = 0.24).
- **Image policy alone on these episodes: 16.7%.** This is the single policy-alone number to quote. The earlier blocks
  gave 14.0–20.3%.
- **Waypoint model × gate (exploratory 2×2, with batch Z's rows):**

  | | Plan at every decision | Score gate |
  |---|---|---|
  | Eric's waypoints (goal anywhere) | 33.0% | 50.0% |
  | **Waypoints on goals within 50** | 28.0% | **90.3%** |

  - The gate helps with either waypoint model: +17.0 points with Eric's (85 vs 34, p < 10⁻⁵).
  - The near-goal waypoints only pay off once the gate is on: +40.3 with the gate, −5.0 (n.s.) when planning
    everywhere. Planning everywhere fails before the grasp with either model, so the waypoint quality never gets used.
  - The threshold 66.1 was set for the 50-step model and was not re-tuned for Eric's, so its 50.0% may be a slight
    underestimate.
- **Wall-clock** in this batch is not comparable to batch Z's: 12 jobs of different cost shared one GPU. Within the
  batch, decision time per episode was 4.3 s for the gate, 4.7 s for plan-while-held and 5.8 s for plan-near-or-held.

### 5.2 Score gate vs random gate, and vs always planning (pre-registered confirmation)

Batch W (`own_lewm/jobs_cudaW.txt`): new episodes 320–379, 300 episodes per row. Thresholds were fixed beforehand
from the 25th/50th/75th percentiles of the guess cost on episodes 200–259. These runs used the earlier controller
(section 3.5): a free-space detector skipped planning in free space before the gate was asked, and a held detector set
the gripper rule. Section 5.1 shows the gate gives the same result without either.

| Gate | Success | CEM iters / decision | CEM iters / episode | Paired |
|---|---|---|---|---|
| Always plan | 90.3% | 6.47 | 129 | |
| **Score gate, τ = 66.1 (median)** | **90.0%** | **3.09** | **68** | **vs random p=0.5: 81 vs 17, p < 10⁻⁹, +21.3 [15.7, 27.3]**; vs always: 20 vs 21, p = 1.0, −0.3 [−4.3, 3.7] |
| Random gate, p = 0.5 | 68.7% | 3.20 | 89 | |
| Score gate, τ = 6.65 (25th pct) | 89.0% | 4.98 | 97 | vs random p=0.75: 35 vs 20, p = 0.058 |
| Random gate, p = 0.75 | 84.0% | 4.83 | 111 | |
| Score gate, τ = 274.7 (75th pct) | 81.7% | 1.90 | 46 | vs random p=0.25: 102 vs 15, p < 10⁻¹⁰ |
| Random gate, p = 0.25 | 52.7% | 1.58 | 50 | |
| Hand-written rule: plan only while the cube is held | 87.3% | 4.30 | 93 | vs score gate: 20 vs 28, p = 0.31 |

**Pre-registered hypotheses and outcomes:**
- **H1, score gate beats random at matched compute: supported.** +21.3 points.
- **H2, non-inferior to always-planning within 3 points with fewer iterations:**
  - the point estimate meets it: −0.3 points at 53% of the iterations;
  - the confidence interval does not: its lower bound, −4.3, is past the 3-point margin;
  - pooled with the exploratory run below (post hoc, 600 episodes): 91.0% vs 90.0%, +1.0 [−2.0, 4.2], at 65 vs 130
    iterations per episode.
  - Report it as "matches always-planning at about half the CEM iterations (pooled CI within 3 points; the single
    pre-registered run's CI is wider)".

**Exploratory first run** (episodes 260–319; same setup, τ = 66.1):
- score gate 92.0% at 3.02 iterations per decision;
- random gate p = 0.5: 71.7% at 3.27;
- always plan: 89.7% at 6.53;
- score vs random: 74 vs 13, p < 10⁻¹⁰.

**Threshold sweep (exploratory; only the median comparison was pre-registered):** the score gate is ahead of the
matched random gate at every budget, by more as the budget shrinks:
- +5.0 points at 75% planning (not significant, p = 0.058);
- +21.3 at 50%;
- +29.0 at 25% (both p < 10⁻⁹).

This is the success-vs-compute figure: x = CEM iterations per episode, y = success, one line for score, one for
random, plus the always-plan and plan-everywhere points.

**Why random loses:** the random gate skips half the carry decisions, which is where the policy's guesses are bad.
74 of its 94 failures end mid-carry, vs 16 of 30 for the score gate. The score gate plans on 70% of carry decisions
and 5% of near-cube ones; the random gate on about 50% of each.

**The hand-written rule** ("plan only while held", using the earlier held detector as a phase signal) is the obvious alternative to a learned score. It is no better
than the score gate (87.3% vs 90.0%, n.s.) and uses 37% more compute (93 vs 68 iterations per episode), because the
score also skips the 30% of carry decisions where the guess is already good.

### 5.3 The waypoint model's goal horizon: the biggest single gain

`train_waypoint_flow.py --goal-max N` draws the hindsight goal uniformly from the next N steps of the same trajectory,
instead of the whole remaining trajectory (about 1,000 steps). Nothing else changes. These runs used the
always-plan controller with the earlier free-space detector (section 3.5); the waypoint comparison is paired within
that controller.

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
- **Three CEM seeds** (episodes 200–259): 50-step vs Eric's waypoints, +33.0 points [29.2, 36.8]. The 50-step
  controller scores 89.7 / 89.0 / 91.0% across seeds, and 89.2% over 1,800 episodes.
- **Why it works: goal-blindness.**
  - Offline, Eric's waypoint model has the same prediction error with the true goal and with a random wrong goal (2.7
    vs 2.8 for goals 5–25 steps away). It ignores the goal.
  - The 50-step model is strongly goal-sensitive at near distances (1.9 vs 8.6).
  - In play data, what happens in the next 5 steps barely depends on a goal 500 steps away, so far-goal training
    teaches the model to ignore goals.
- **The task goal still matters in closed loop**, even for Eric's waypoint model. On the fresh blocks with Eric's
  model:
  - giving the waypoint model another task's goal drops success to 0.3% (0 vs 176);
  - giving the policy a wrong goal costs only 6 points (p = 0.06).

  The waypoints carry the task. A small per-step goal bias compounds over 20–40 decisions; the 50-step model makes
  each step goal-sensitive.
- **Why a 50-step window fits:** the controller finishes in 70–100 steps, so the remaining distance to the goal is
  under about 50 steps for most of the episode, though not at the start.

### 5.4 Policy vs planning: why the gate works

| Configuration | Success | Episodes |
|---|---|---|
| Image policy alone, task goal image (no waypoints, no planning) | 14.0% (test), 15.0% (test + fresh), 20.3% (320–379), **16.7% (380–439, batch Z2; quote this one)** | 300 / 600 / 300 / 300 |
| Waypoint controller, CEM never runs (policy chunk executed directly) | 15.0% | 200–259, 300 |
| Waypoint controller with CEM | 89.7% | same 300 |

World-model cost of the policy's guess vs the waypoint, median per decision (episodes 200–259):

| Phase | Guess cost | Cost of CEM's chosen chunk | How far CEM moved the chunk (z-scored) |
|---|---|---|---|
| Near the cube | 6.05 | 0.36 | 1.60 |
| **Carrying the cube** | **206.8** | 4.09 | 2.60 |

- The policy reaches and grasps the cube: alone, it gets at least to the carry phase in 298 of 300 test episodes. But
  231 of those stall in the carry, because its guesses while carrying are far from where the waypoint says to go.
- CEM fixes exactly those guesses. **Planning is worth the most where the guess is worst, and the guess cost says
  where that is.** This is the whole idea of the gate.
- A useful framing for the discussion: with the image policy's guesses, CEM adds about 75 points (15% → 90%). With
  better guesses, it adds less (section 5.6: 71% → 94%). The gate measures guess quality per decision, so it spends
  planning where it matters.

### 5.5 How the system was built (test episodes 0/40/60, 300 paired episodes)

Each row adds one change to the row above. From row 3 on, CEM copied the policy's gripper only while the cube was
held (rows 3–5 read "held" from the simulator, the next two from the earlier held detector, section 3.5). The gate's
90.3% replication on episodes 380–439 uses the final method (gripper copied always, no detectors).

| Step | Success |
|---|---|
| Image policy alone, no planning | 14.0% |
| Eric's hierarchy: flow waypoints (1 sample), CEM K=10 everywhere, policy proposals | 9.0% |
| + gripper fix (CEM copies the policy's gripper while carrying) | 12.7% |
| + average 8 flow samples per waypoint | 34.0% |
| + average 32 flow samples | 42.7% |
| + waypoint model trained on goals within 50 steps, planning everywhere (camera-only) | 57.3% |
| **+ score gate, τ = 66.1** (episodes 320–379; 90.3% on new episodes 380–439) | **90.0%** at a quarter of the CEM iterations |

- **Sample averaging** works because single flow samples are noisy; averaging 32 gives a stable waypoint. 32 vs 8
  samples, on the runs in this table: 66 vs 40 paired, p = 0.015. The pre-registered version used a second run: 63 vs
  42, p = 0.050, which fails a 3-test correction. Pooled over both runs (post hoc): +7.8, p = 0.002.
- The last row is on different episodes from the others. Batch Z (section 5.1) gives the clean same-episode
  comparison against planning everywhere.

### 5.6 Image-policy variants (exploratory; optional for the report)

Retraining the image policy on near goals, as for the waypoint model (`train_policy.py --goal-max 50`,
`--goal-mix p`). These runs used the earlier always-plan controller (section 3.5).

| Image policy | Episodes | Alone | Full controller | Eric's policy, full controller, same episodes |
|---|---|---|---|---|
| Eric's (goal anywhere) | test + fresh (600) | 15.0% | 88.7% | — |
| Goals within 50 | test + fresh (600) | **70.3%** | 77.3% | 88.7% (worse: it grasps less reliably) |
| Mixed (half within 50, half anywhere) | 200–319 (600) | **73.5%** | 91.0% | 89.7% (47 vs 39, p = 0.45) |

- **Near-goal image policies are far better alone** (15% → 70–74%). A planner-free system at 74% is itself a useful
  data point.
- **Inside the full system they add little**, because planning already fixes the carry.
- **Best image-only system (exploratory):** near the cube and while carrying, a goals-within-50 policy, given the
  **dataset frame nearest to the waypoint** as its goal image, seeds CEM.
  - 94.3% (episodes 320–379) vs 90.3% for the standard controller (21 vs 9, p = 0.043).
  - Without CEM it drops to 71.3%: it still needs the planner.
  - Nearest-frame retrieval needs data covering the scene (a 200k-frame bank), so treat it as a diagnostic that near
    goal images help, not as a general method.

### 5.7 Earlier compute findings (supporting; with Eric's original waypoints)

- **Compute plateau:** K = 3 is 13–15 points worse than K = 10; K = 20 / 30 add nothing reliable.
- **Disagreement gate (a negative result):** K = 10 where the 32 flow samples disagree, else K = 3.
  - It beats random allocation at matched compute (test 68 vs 42, p = 0.017; fresh 66 vs 36, p = 0.004).
  - But it is no better than a rule based on the task phase: disagreement is above threshold on 3% of free-space
    decisions, 63% near the cube and 99% while carrying.
  - The score gate is better because it measures the *policy's guess*, not the waypoint's uncertainty.
- **Planning two chunks ahead hurts** (−12 points, p < 0.001); one chunk to a 5-step waypoint is right for this
  planner.

### 5.8 Second environment (two cubes): negative

- **Environment:** OGBench `visual-cube-double` (two cubes, both must reach their targets; 500-step episodes).
- **Retrained from scratch** with the same recipes:
  - LeWM, capped at 4.5 h on one H100 (43 epochs instead of 88). Its validation prediction error fell steadily, far
    below the random-action baseline, so the world model itself trained normally.
  - Eric's image policy recipe and a mixed-goal policy;
  - waypoints with goals anywhere vs within 50.
- **Calibration** (episodes 20–39, 50-step waypoints + image policy + CEM K = 10):
  - **0 of 100 episodes solved.** All ran to the 500-step limit.
  - The arm reached a cube in about half of them but **never lifted one**.
  - The planned gate comparisons were dropped, since there is nothing for a gate to save when nothing succeeds.
- **Reduced test run** (`own_lewm/jobs_cudaXr.txt`, written before any test episode), 300 test episodes each:
  - the image policy alone;
  - a mixed-goal policy alone;
  - planning everywhere with 50-step and with goal-anywhere waypoints.

  - Held phase for the plan-everywhere rows came from the simulator (a privileged upper bound), because the learned held
    detector had nothing to learn from when calibration never lifted a cube.

  | Controller (test blocks 0/40/60, 300 episodes each) | Success | Task 1 | Tasks 2–5 | CEM iters / episode |
  |---|---|---|---|---|
  | Image policy alone (Eric's recipe) | 2.0% (6) | 4/60 | 2/240 | 0 |
  | Mixed-goal image policy alone | **8.0% (24)** | 21/60 | 3/240 | 0 |
  | Plan everywhere, 50-step waypoints | 0.0% (0) | 0/60 | 0/240 | 1000 |
  | Plan everywhere, goal-anywhere waypoints | 3.0% (9) | 7/60 | 2/240 | 987 |

  - **Paired tests (exact McNemar):** mixed policy vs Eric's policy 23 vs 5 (p < 0.001); goal-anywhere vs 50-step
    waypoints 9 vs 0 (p = 0.004); planning with goal-anywhere waypoints vs the policy alone 9 vs 6 (p = 0.61, no
    difference); mixed policy vs the best planner 22 vs 7 (p = 0.008).
  - **Where it fails (furthest phase reached):** planning with 50-step waypoints never lifts a cube (164 episodes stop
    at approach, 136 at grasp), matching the calibration. The policies and the goal-anywhere planner do lift: most
    episodes end in carry or place, then time out.
  - **The single-cube ordering reverses:** 50-step waypoints were the largest single-cube gain but are the worst here,
    and planning adds nothing over the policy. Nearly all successes are on task 1, the easiest task; tasks 2–5 are
    at most 3 of 240.
- **For the report:** state this as a limitation. The ingredients the method relies on (an image policy that reliably
  grasps, waypoints that carry the task) do not transfer to two cubes at this data and training scale. OGBench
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
- **Real frames as subgoals:** SPTM (1803.00653), SoRB (1906.05253) (relevant to section 5.6's nearest-frame goals).

**Defensible claims (worded carefully):**
1. **A training-free gate for when to plan.**
   - It reuses the planner's own world model to check the policy's guess with one predictor call.
   - It beats a matched random gate in two pre-registered runs: +21 points (batch W, 50% planning) and +47 points
     (batch Z, 31% planning, no detectors). In an exploratory sweep it is ahead at all three budgets, significant at
     two.
   - It matches always-planning (within the planning phases) at about half the CEM iterations.
   - Unlike Gao et al., it needs no learned predictor or failure labels.
2. **The same check decides where to plan.**
   - Planning at every decision is harmful as well as expensive: 28% with the final gripper rule (58–59% with an
     earlier one).
   - The gate alone reaches 90%, planning almost only while carrying, without any phase information. Pre-registered
     in batch Z: +62 points over planning everywhere at 18% of its iterations.
   - A hand-written phase rule is no better than the score and uses more compute.
3. **Goal-blindness of subgoal generators trained on far goals, and the fix.**
   - The fix: train on goals within the distance the controller actually faces, which takes 57% to 88%.
   - Measured offline as true-goal vs wrong-goal error.
   - This extends Zhou et al. from policies to subgoal generators.
4. **Planning's value tracks guess quality, measured per decision:** guess cost 0.6 in free space, 6 near the cube,
   about 210 while carrying. CEM rescues the carry (15% → 90%).
5. **Negative results:**
   - the waypoint-disagreement gate reduces to a phase rule;
   - a better image policy alone (70–74%) does not make the full system better;
   - planning two chunks ahead hurts;
   - two cubes: at most 8% (a policy alone); planning everywhere 0–3%, no better than the policy.

**Do not claim:** a new architecture, a new world model, or state-of-the-art on OGBench. Our protocol (official
200-step tasks from pixels, unlabelled play data) is harder than LeWM's 50-step near-goal Cube protocol, so numbers are
not directly comparable with papers using that protocol.

---

## 7. Caveats (put these in the report)

- **One task family.** The two-cube replication failed at the system level (section 5.8), so every positive result
  here is on single-cube pick-and-place only.
- **One CEM seed per row** except the three-seed check in section 5.3, the repeated main configuration (1,800
  episodes), and the gate and random gate in batch Z2 (two seeds each: gate 90.3 / 89.7%, random 43.7 / 39.0%). A
  repeat of the same configuration moves by about ±2–5 points; paired tests account for this.
- **Paired seeds are not exact repeats.** OGBench takes two unseeded random actions before rendering the goal image,
  so goal images differ slightly between runs of the same seed. This adds noise to paired tests but does not bias
  them.
- **Compute is CEM iterations, not wall-clock.** Wall-clock is dominated by the 32-sample waypoint model; the gate
  saves about 35% of decision time vs planning everywhere, and about 10% vs always planning within the planning
  phases (section 3.4).
- **The gate's non-inferiority to always-planning** is shown on the pooled 600 episodes (post hoc), not by the single
  pre-registered run's CI. Against the privileged "plan only while held" rule (batch Z2) the gate is 1.0 point lower,
  n.s., but the CI reaches −4.7: say "matches", not "non-inferior".
- **The gate threshold** was fixed from earlier episodes, never from the episodes it is reported on. One threshold
  (66.1) was used for all main results; a sweep is in section 5.2.
- **Earlier controller versions had a free-space detector and a held detector** (section 3.5). Several tables were
  measured with them; the gate's result was shown not to depend on either. Batch Z2 re-measures the strong
  baselines (plan while held, plan near or held) with the final method's settings.
- **The image policies see the task goal image, not the waypoint.** Section 5.6 shows that feeding near goal images
  helps. A generated near-goal image (SuSIE-style) or a policy that takes the latent waypoint is the general version,
  and is future work.
- **The latent policy is set aside, not hidden.** If a reviewer or TA asks "why not a latent policy?", the answer and
  the numbers are in `side_latent_policy/SIDE_RESULTS_latent_policy.md`.

---

## 8. Suggested report structure and figures

1. **Introduction:** fast-but-unreliable policies vs reliable-but-expensive planning; long horizons from pixels.
2. **Background:** LeWM, CEM, goal-conditioned BC, flow matching.
3. **Method:**
   - 3.1 hierarchy (waypoints, policy proposals, CEM), with the per-step diagram from section 3.2;
   - 3.2 near-goal waypoint training;
   - 3.3 the score gate.
4. **Experiments:**
   - 4.1 protocol (section 2);
   - 4.2 main result: score gate vs random gate at matched planning rate (lead with this), vs the privileged
     plan-while-held rule, and vs planning everywhere (section 5.1, batches Z and Z2), with the per-phase planning
     table and the waypoint × gate 2×2;
   - 4.3 gate vs random across budgets and vs always planning (section 5.2): the success-vs-compute figure;
   - 4.4 why it works: guess cost by phase (section 5.4);
   - 4.5 waypoint goal horizon (section 5.3; line plot of success vs goal window: anywhere / 200 / 100 / 50 / 25);
   - 4.6 building the system (section 5.5, as a bar chart);
   - 4.7 second environment (negative, section 5.8).
5. **Discussion:** planning value vs guess quality; negative results; wall-clock.
6. **Limitations and future work:** one environment family; wall-clock dominated by the waypoint sampler; generated
   near-goal images; a continuous number of CEM iterations from the score instead of 0 or 10.

Existing figures you can reuse or regenerate (`own_lewm/results/compute_cuda/`): `fig_goalmax.png` (goal horizon).
Videos and frames from the earlier guide are in `own_lewm/results/guide_media/`. The success-vs-compute figure for the
gate does not exist yet; make it from the numbers in sections 5.1 and 5.2.

---

## 9. Reproducing and finding things

| What | Where |
|---|---|
| Controller (CEM, gate, all options) | `own_lewm/closed_loop_budget.py` (batches Y and Z ran on md5 c3d60ab3…, batch T on 1e54ee17, batch W on 4bc7914a; later changes only added options, which are off by default, most recently `--frame-size` and extra fields in `--save-frames` for the video) |
| Waypoint model training (`--goal-max`) | `own_lewm/train_waypoint_flow.py` |
| Image policy training (`--goal-max`, `--goal-mix`) | `own_lewm/train_policy.py` |
| Job files with pre-registration headers | `own_lewm/jobs_cudaT.txt` (first gate run), `jobs_cudaW.txt` (gate confirmation), `jobs_cudaY.txt` (plan everywhere vs gate), `jobs_cudaZ.txt` (gate with no detectors), `jobs_cudaX.txt` / `jobs_cudaXr.txt` (two cubes) |
| Pod runner | `own_lewm/run_pod.sh`, `run_podX.sh` |
| Per-episode results, every configuration | `own_lewm/results/compute_cuda/compact_cuda.json` (format in `export_compact.py`) |
| Long-form results log | `own_lewm/results/compute/README.md` |

**Configuration names** in `compact_cuda.json`:
- `yplanall`: plan everywhere;
- `yplanallgate66`: score gate (no free detector);
- `zgate`, `zrand`, `zplanall`: batch Z (the final method and its controls); `zgateheld`: the same gate with the earlier held-detector gripper rule;
- `ericgate66`, `ericgate7`, `ericgate275`: score gates in batch W;
- `ericgaterand50`, `ericgaterand75`, `ericgaterand25`: random gates;
- `ericgateheld`: the hand-written "plan only while held" rule (section 5.2 baseline);
- `flowg50rtpixfree10m32`: always plan within the planning phases (earlier controller);
- `flowg50rtnocempixfree10m32`: no CEM;
- `fixed0`, `ygcbcalone`: Eric's image policy alone;
- `pol0alone` (a retrained goal-anywhere control), `pol50alone`, `mixalone`: other image policies alone;
- `imgsplit`, `imgsplitnocem`: section 5.6.

**Checkpoints** (see `checkpoints/README.md`):
- LeWM, Eric's image policy and Eric's waypoint model: on HF `ericjkge/ogb-cube` (`lewm.pt`, `policy_chunk5.pt`,
  `waypoint_flow.pt`);
- `checkpoints/waypoint_flow_g50.pt` (md5 6b9954fc…): the 50-step waypoint model, the only new file the final method needs;
- `checkpoints/policy_chunk5_g50.pt` (ec744097…), `policy_chunk5_mix50.pt` (d884229a…), `policy_chunk5_g0control.pt`:
  image-policy variants (section 5.6);
- `own_lewm/results/compute_cuda/held_clf_m32.pt`: the earlier held detector, only needed to re-run old rows;
- latent-policy checkpoints: `side_latent_policy/checkpoints/` (not part of the report).

**Example command** (the final method on one block; use `--cem-gate random --cem-gate-p 0.32` for the control, or
drop `--cem-gate` to plan everywhere):

```bash
python closed_loop_budget.py --lewm ckpt/lewm.pt --gcbc ckpt/policy_chunk5.pt --episodes 20 --first-ep 320 \
  --device cuda --seed-per-episode --deterministic --rule fixed --iters 10 \
  --policy-gripper always \
  --waypoints flow --flow-samples 32 --flow ../checkpoints/waypoint_flow_g50.pt --cem-gate cost --cem-gate-thresh 66.1 \
  --out cl_gate_ep320-339.json
```

**What is in git (branch `main`):** this brief; the analysis-ready tables in `report_data/`; all code in `own_lewm/` (controller, training, analysis,
plotting and video scripts, pod runners); every job file with its pre-registration header; all per-episode results
(`own_lewm/results/compute_cuda/compact_cuda.json`, the raw two-cube files in `compute_cudaX/`, the earlier local runs in
`compute/`, and the full per-decision logs of batch Z2 in `compute_cuda/raw_z2/`) and figures; the pod launch scripts
(`own_lewm/pod/`); the new checkpoints (`checkpoints/`; the world model, Eric's policy and Eric's waypoint model are on
HF `ericjkge/ogb-cube`); the guide/primer media with the raw frame arrays (`own_lewm/results/guide_media/`); and the
video assets (`video_assets/`, all 250 single-controller clips included, see its README). The latent policy is separate, in
`side_latent_policy/`.

---

## 10. Glossary

| Term | Meaning |
|---|---|
| Chunk / block | 5 consecutive actions, executed open-loop |
| Decision / replan | the point every 5 steps where the controller chooses the next chunk |
| Waypoint | a latent (world-model) state the flow model proposes for 5 steps ahead |
| Guess / proposal | the image policy's chunk at a decision; executed directly, or used to seed CEM |
| CEM, K | cross-entropy method; K = iterations (each 300 candidates, 30 elites) |
| Guess cost c₀ | ‖world model's predicted latent after the guess − waypoint‖², from one predictor call |
| Score gate | run CEM only if c₀ > τ; otherwise execute the guess |
| Random gate | run CEM with probability p (matched-compute control) |
| Plan everywhere | run CEM at every decision |
| Gripper fix | CEM copies the policy's gripper command instead of searching it |
| Free / near / carrying | phase labels used only for analysis: hand away from the cube / within 5 cm of it / cube lifted more than 1 cm |
| Camera-only | no simulator state at run time |
