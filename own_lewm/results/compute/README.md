# Adaptive planning compute in the LeWM hierarchy

Where should a planner spend its CEM iterations during a full 200-step cube task, and does spending them adaptively
beat a fixed budget? This is the adaptive-gate part of the proposal, redone on the hierarchical controller (the
README's 23% setting: LeWM + CEM + policy proposals, oracle waypoints 5 steps ahead, 1-block plans, replanning every
block).

**Reading order.** For the final report, read `FINAL_REPORT_BRIEF.md` at the repo root first. Update 10 records the report framing and the pending batches. Update 9 is the score gate confirmed on 300 new episodes, and an image-only system at 94.3%. Update 8 is the planning gate, a GC-IDM-style baseline and a mixed-goal image
policy, on 300 new episodes. Update 7 is why the latent policy works, checked on new episodes, with an independent
code review. Update 6 is which policy to pair with the 50-step waypoints. Update 5 is the goal-horizon
finding. Update 4 corrects two Update 3 claims: the lost fallback did not replicate (P2), and the "waypoint quality
is the largest gap" framing is replaced by the goal-horizon finding of Update 5.

## Update 11: batch Z2, strong baselines, a second CEM seed and waypoint × gate (300 episodes, 2026-12-01)

`jobs_cudaZ2.txt`, pre-registered (commit `bef71f4`) on batch Z's episodes 380–439, final-method settings (gripper
always copied, K = 10, 32 waypoint samples). One RTX 4090, about 25 minutes of runs. Paired against batch Z's `zgate`.

| Row | Success | Iters / ep | vs zgate (row only vs gate only) |
|---|---|---|---|
| `z2gate_s1` score gate, `--torch-seed 1` | 89.7% | 62 | 15 vs 17, p = 0.86 |
| `z2held` plan only while held (simulator phase) | 91.3% | 90 | 17 vs 14, p = 0.72, +1.0 [−2.7, 4.7] |
| `z2nearheld` plan near or while held (simulator phase, `--rule phase --phase-iters 10 10 0`) | 80.7% | 146 | 17 vs 46, p = 0.0003 |
| `z2rand_s1` random gate p = 0.32, `--torch-seed 1` | 39.0% | 106 | 4 vs 158 |
| `z2policy` image policy alone | 16.7% | 0 | 1 vs 222 |
| `z2ericgate` Eric's waypoints + gate | 50.0% | 70 | 8 vs 129 |
| `z2ericplanall` Eric's waypoints, plan everywhere | 33.0% | 350 | 3 vs 175 |

- H3 (gate within 3 points of each privileged rule, fewer iterations): point estimates yes; vs plan-while-held the CI
  reaches −4.7 from the gate's side.
- H4 (gate beats random, second seed): 158 vs 6, p < 10⁻³⁸, +50.7 [44.7, 56.7].
- Eric's waypoints: gate vs plan everywhere 85 vs 34, p < 10⁻⁵ (+17.0). 50-step vs Eric's waypoints under planning
  everywhere: 50 vs 65, p = 0.19 (n.s.).
- Compact per-episode results are merged into `../compute_cuda/compact_cuda.json` (keys `z2*`).

## Update 10: report framing, where-to-plan check (batch Y) and the second environment (batch X)

**Framing for the final report (agreed with Eric, 2026-11-30).** The report covers:
- the image policy;
- learned waypoints (goals within 50 steps);
- the phase detectors, which decide where to plan;
- the score gate, which decides when to plan.

The latent policy is set aside (`../../../side_latent_policy/SIDE_RESULTS_latent_policy.md`). The report's single source is
`../../../FINAL_REPORT_BRIEF.md`.

**Batch Y (single cube, `jobs_cudaY.txt`, pre-registered).** The 50-step-waypoint controller with the image policy had
never been run without the free-space hand-off. Batch Y runs, on the same episodes as batch W (320–379) and on test
0/40/60:
- planning everywhere (`yplanall`);
- the score gate without the free detector (`yplanallgate66`);
- the image policy alone.

Results (600 paired episodes for the pre-registered test):

| Controller | Success | CEM iters / episode | Paired |
|---|---|---|---|
| Plan everywhere (`yplanall`) | 58.2% (320–379: 59.0%; test: 57.3%) | 282 | |
| Free-space hand-off (`flowg50rtpixfree10m32`) | **89.8%** (90.3%; 89.3%) | 129 | **208 vs 18, p < 10⁻¹⁰, +31.6 [27.5, 35.7]** (pre-registered H1: supported) |
| Score gate, no free detector (`yplanallgate66`, 320–379) | **90.0%** | 68 | vs plan everywhere 107 vs 14; vs gate + detector (`ericgate66`) 24 vs 24 |
| Image policy alone (`ygcbcalone`, 320–379) | 20.3% | 0 | |

- **Planning everywhere hurts:** 147 of its 251 failures never lift the cube (18 of 61 with the hand-off).
- **The gate alone reproduces the detector's effect (exploratory).** It plans on 3 of 2,273 free-space replans, 4% near
  the cube and 70% while holding. Median guess cost is 0.6 in free space, 3.9 near the cube and 218 while holding.
  Wall-clock decision time is 2.77 s per episode vs 4.25 s for planning everywhere (same pod).

**Batch X outcome so far.** Calibration on two cubes solved 0 of 100 episodes. The arm reached a cube in about half of
them, never lifted one, and every episode ran to the 500-step limit. Every calibration replan was labelled free, so the
held/free detectors are one-class and the gate thresholds are meaningless (q50 196). The world model trained normally
(validation error far below the random-action baseline).

The revised `jobs_cudaX.txt` was therefore not run. `jobs_cudaXr.txt`, written after calibration and before any test
episode, runs only the configurations that do not need the detectors, on test blocks 0/40/60:
- the image policy alone;
- the mixed-goal policy alone;
- planning everywhere with g50 and with g0 waypoints, held phase from the simulator.

Results (300 episodes each, paired seeds; raw files in `results/compute_cudaX/`):

| Config | Success | Task 1 | Tasks 2–5 | CEM iters / ep | Furthest phase |
|---|---|---|---|---|---|
| xgcbcalone (goal-anywhere GCBC) | 2.0% (6) | 4/60 | 2/240 | 0 | mostly carry (153) / place (88) |
| xmixalone (mixed-goal GCBC) | 8.0% (24) | 21/60 | 3/240 | 0 | mostly carry (151) / place (88) |
| xplanallsimg50 | 0.0% (0) | 0/60 | 0/240 | 1000 | approach 164, grasp 136 (never lifts) |
| xplanallsimg0 | 3.0% (9) | 7/60 | 2/240 | 987 | carry 93, place 139 |

McNemar: mix vs gcbc 23/5 (p = 0.0009); g0 vs g50 9/0 (p = 0.004); g0 plan vs gcbc 9/6 (p = 0.61); mix vs g0 plan 22/7
(p = 0.008). H1 (g50 beats g0) is reversed on two cubes. Planning adds nothing over the policy here.

**Batch X revision (second environment, two cubes).** `jobs_cudaX.txt` was revised before any model for that
environment had finished training. The original plan (11 configurations, 33 jobs) included four latent-policy rows:
- `xlatplan`, `xlatplannocem`, `xlatall`, `xlatalone`;

and three primary hypotheses:
- the phase split vs each component;
- goal horizon;
- the score gate vs random.

The revised plan (13 configurations, 39 jobs) drops the latent rows and adds:
- planning everywhere (`xplanall`);
- the score gate without the detector (`xplanallgate50`);
- the threshold sweep (q25/q75 vs random p = 0.75/0.25).

Its primary hypotheses are now:
- H1: goal horizon, g50 vs g0;
- H2: hand-off vs plan everywhere;
- H3: score gate at q50 vs random p = 0.5.

The latent policy is still trained on the pod (it shares the latent cache), but it is not evaluated.

**Batch Z (single cube, `jobs_cudaZ.txt`, pre-registered; new episodes 380–439).** The final method is the score gate
(τ = 66.1) with no free-space detector. The primary rows have no held detector either (the gripper is copied on every
decision). The random gate's p = 0.32 was fixed from batch Y's gate planning rate.

| Controller | Success | CEM iters / episode | Share planned (free / near / carrying) | Paired |
|---|---|---|---|---|
| Score gate (`zgate`) | **90.3%** | 65 | 31% (1 / 4 / 69%) | |
| Random gate p = 0.32 (`zrand`) | 43.7% | 105 | 32% (32 / 30 / 32%) | gate vs random 144 vs 4, p < 10⁻³⁶, +46.7 [40.7, 52.7] (H1 supported) |
| Plan everywhere (`zplanall`) | 28.0% | 356 | 100% | gate vs plan everywhere 196 vs 9, p < 10⁻⁴⁶, +62.3 [56.0, 68.7] (H2 supported) |
| Score gate + held detector (`zgateheld`) | 90.3% | 63 | 30% | vs gate alone 18 vs 18 |

- Planning everywhere without the held detector (28.0%) is far worse than with it (58–59%, batch Y): CEM searches the
  gripper during grasps. The gate rarely plans during grasps, so it does not need the detector.
- Decision time per episode on the same pod: 2.7 s (gate), 3.0 s (random), 5.6 s (plan everywhere).

## Update 9: the score gate is confirmed on new episodes, and an image-only system nearly matches the latent one (300 new episodes)

**Setup.** Batch W (`jobs_cudaW.txt`, written before any run). Episodes 320–379 (blocks 320/340/360), never used before;
`closed_loop_budget.py` md5 4bc7914a. Thresholds were fixed from Eric's guess-score quantiles on episodes 200–259
(q25 / q50 / q75 = 6.65 / 66.1 / 274.7). All rows use the 50-step flow waypoints and the learned held/free detectors.
Paired by environment seed; two-sided exact McNemar; 95% bootstrap CIs on the paired difference.

| Configuration | Success | CEM iters/replan | CEM iters/episode | Paired |
|---|---|---|---|---|
| Baseline: Eric's GCBC guesses, always CEM (`flowg50rt`) | 90.3% | 6.47 | 129 | |
| **Score gate, threshold q50 = 66.1** (primary) | **90.0%** | **3.09** | **68** | **vs random p=0.5: 81 vs 17, p < 10⁻⁹, +21.3 [15.7, 27.3]**; vs always 20 vs 21, p = 1.0, −0.3 [−4.3, 3.7] |
| Random gate, p = 0.5 | 68.7% | 3.20 | 89 | |
| Score gate, threshold q25 = 6.65 | 89.0% | 4.98 | 97 | vs random p=0.75: 35 vs 20, p = 0.058 |
| Random gate, p = 0.75 | 84.0% | 4.83 | 111 | |
| Score gate, threshold q75 = 274.7 | 81.7% | 1.90 | 46 | vs random p=0.25: 102 vs 15, p < 10⁻¹⁰ |
| Random gate, p = 0.25 | 52.7% | 1.58 | 50 | |
| Phase gate (plan only while held) | 87.3% | 4.30 | 93 | vs always 16 vs 25, p = 0.21 |
| **Image-only split:** Eric's GCBC in free space, goals-within-50 GCBC with nearest-frame goals seeding CEM | **94.3%** | 5.90 | 98 | vs always 21 vs 9, p = 0.043, +4.0 [0.3, 7.7]; vs latent 6 vs 12, p = 0.24 |
| Same, no CEM | 71.3% | 0 | 0 | with CEM 77 vs 8, p < 10⁻¹⁰ |
| *Latent prior where CEM plans (`latplan`), reference* | *96.3%* | *5.98* | *90* | *vs always 22 vs 4, p < 0.001* |

**Results against the pre-registration:**
- **H1 (score gate beats a random gate at matched compute): supported.** 90.0% vs 68.7%, +21.3 points. The gate
  plans on about half the replans, as on episodes 260–319 (92.0% vs 71.7% there).
- **H2 (non-inferior to always-CEM within 3 points, with fewer iterations): point estimate yes, CI not.** It is −0.3
  points with 53% of the CEM iterations per episode, but the lower CI bound (−4.3) is beyond the 3-point margin.
  Pooled with episodes 260–319 (post hoc, 600 episodes) it is 91.0% vs 90.0%, +1.0 [−2.0, 4.2], at 65 vs 130
  iterations per episode. That pooled CI is inside the margin, but it was not the pre-registered test.
- **Threshold sweep (exploratory):** the score gate beats the matched random gate at every threshold, by more as the
  budget shrinks (+5.0, +21.3, +29.0 points at 75/50/25% planning). At the median threshold the gate spends its
  iterations almost only while the cube is held: 7.0 iterations per held replan, 0.5 near the cube, 0.05 in free
  space. The random gate spreads them evenly (4.8 held, 4.7 near, 0.4 free), so it skips half the contact replans.
- **The phase gate** (plan only while held) is no better than the score gate and uses more compute (87.3%, 93 iters/ep).

**Image-only system.** Without any latent policy, Eric's GCBC in free space plus a GCBC retrained with goals within
50 steps (seeded with the nearest dataset frame to the waypoint) reaches 94.3%. That is 4.0 points above Eric's
system (p = 0.043) and 2 points below the latent prior (not significant). Unlike the latent prior, it **needs CEM**:
without CEM it drops to 71.3% (the latent prior without CEM held 95.6% in Update 8). So search matters exactly when the
guesses come from a policy that only sees images; with a stronger guess, search adds little. The nearest-frame goal
needs a dataset that covers the scene, so this is a diagnostic, not a general method.

**Caveats:** one CEM seed per row; the gate's extra predictor call is not counted (1 call vs 300 per iteration); the
image split was exploratory.

## Update 8: the planning gate, a GC-IDM-style baseline and a mixed-goal image policy (300 new episodes)

**Setup.**
- Episodes 260–319 (blocks 260/280/300), never used before. Jobs and hypotheses in `jobs_cudaT.txt`, written before any
  run. `closed_loop_budget.py` md5 1e54ee17 adds:
  - `--cem-gate cost|random|held` with `--cem-gate-thresh` / `--cem-gate-p`;
  - `--latent-policy-goal final`.
- **Score gate:** on each replan where CEM would run, one extra predictor call scores the starting guess (world-model
  distance of its predicted latent to the waypoint). If the score is at or below the threshold the guess is executed;
  otherwise CEM runs as usual. Thresholds were fixed from the guess-score quantiles logged on episodes 200–259:
  - latent guesses q25 / q50 / q75 = 1.27 / 3.12 / 7.57;
  - Eric's guesses q50 = 66.1.
- New checkpoints (`ckpt/own_lewm/`):
  - `policy_chunk5_mix50.pt` (md5 d884229a…): GCBC, `--goal-max 50 --goal-mix 0.5`, i.e. half the goals within 50
    steps and half anywhere;
  - `latent_gcidm_goal5to50.pt` (cb150af9…): latent IDM with targets 5–50 steps ahead (`--goal-max 50`), used with the
    task goal latent, as GC-IDM (arXiv 2605.08732);
  - `latent_gcidm_goalanywhere.pt` (9480d282…): latent IDM with targets anywhere ahead.

| Configuration | Success | CEM iters/replan | Steps | Paired |
|---|---|---|---|---|
| Baseline: Eric's GCBC guesses, always CEM | 89.7% | 6.53 | 98 | |
| **Eric's guesses + score gate (thr 66.1; plans on 49%)** | **92.0%** | **3.02** | 99 | vs always 27 vs 20 (p = 0.38); **vs random 74 vs 13 (p < 10⁻¹⁰)** |
| Eric's guesses + random gate (p = 0.5; plans on 50%) | 71.7% | 3.27 | 129 | vs always 13 vs 67 |
| Latent guesses, always CEM (`latplan`) | 96.7% | 6.00 | 72 | vs baseline 29 vs 8 (p < 0.001) |
| Latent guesses, never CEM | 97.0% | 0 | 72 | vs always 6 vs 5 |
| Latent + score gate thr 1.27 / 3.12 / 7.57 (plans on 74 / 51 / 24%) | 98.3 / 96.3 / 98.0% | 4.56 / 3.07 / 1.44 | 71–73 | thr 3.12 vs always 4 vs 5; vs random 6 vs 7 |
| Latent + random gate (p = 0.5) | 96.7% | 3.08 | 72 | |
| Latent + phase gate (plan only while held; 71%) | 98.0% | 4.23 | 72 | vs score gate thr 3.12: 8 vs 3 |
| Final-goal latent IDM (5–50), everywhere, no CEM (GC-IDM-like) | **0.0%** | 0 | 200 | latplan vs this: 290 vs 0 |
| Final-goal latent IDM (anywhere), everywhere, no CEM | 0.0% | 0 | 200 | |
| Final-goal latent IDM (5–50) where CEM plans, GCBC in free space | 98.0% | 6.05 | 70 | vs latplan 8 vs 4 (p = 0.39) |
| Same, no CEM | 95.0% | 0 | 71 | vs latent never-CEM 3 vs 9 |
| Mixed-goal GCBC alone (no planning) | 74.0% | 0 | 133 | (goals within 50: 70.3%; Eric's: ~15%) |
| Mixed-goal GCBC replacing Eric's in the full controller | 92.0% | 6.35 | 86 | vs baseline 22 vs 15 (p = 0.32) |
| Mixed-goal GCBC + latent guesses where CEM plans | 95.3% | 5.94 | 73 | vs latplan 6 vs 10 |

**Findings:**

1. **With poor guesses, the score gate is a real adaptive-compute result** (exploratory in `jobs_cudaT.txt`, to be
   confirmed). With Eric's GCBC guesses:
   - it matches always-planning (92.0% vs 89.7%) at 46% of the CEM iterations;
   - at the same planning rate it beats random allocation by 20 points (74 vs 13 paired).

   Choosing *which* decisions to plan by the guess's own world-model score is what matters; random skipping costs 18
   points.
2. **Pre-registered H1 (latent guesses): non-inferior, but not better than random.**
   - The score gate at the median threshold matches always-CEM (4 vs 5) with half the iterations.
   - It does not beat a random gate (6 vs 7).
   - With good guesses there is almost nothing for CEM to fix (never-CEM is 97.0%), so allocation cannot matter.
   - A phase gate (plan while holding) is no worse (98.0%).
3. **Pre-registered H2: the long-horizon tasks need the phase split, not the waypoints per se.**
   - A GC-IDM-style latent policy aimed at the task goal fails completely when it drives everywhere (0%, 290 vs 0).
     The free-space stall, as with the waypoint follower. GC-IDM reports ~99% on LeWM's 50-step near-goal protocol.
   - Used only near the cube and while carrying, with the GCBC in free space, it matches the waypoint follower (98.0%
     vs 96.7%, 8 vs 4).
   - What carries contact and carrying is a latent IDM trained on near targets. Whether its target is the next
     waypoint or the task goal makes no measurable difference here. Waypoints still enter the free-space detector's
     input (distance to the waypoint).
4. **Mixed goals fix the near-goal GCBC's grasping.**
   - Alone it reaches 74.0%, and grasp failures drop to 6 of 300 (the goals-within-50 GCBC had 109 of 600).
   - In the full controller it no longer hurts (92.0% vs 89.7%, n.s.). The best single image policy so far, but below
     the latent-policy systems (95–98%).

**Three CEM seeds for the main comparisons** (batch U, `jobs_cudaU.txt`, written before the runs; `--torch-seed 0/1/2`,
same 300 episodes 200–259). The results of the first seed-1/2 attempt were lost to a packaging bug and rerun
identically.

| Controller | Seed 0 / 1 / 2 | Mean ± sd |
|---|---|---|
| Eric's waypoint model (goal anywhere) + Eric's GCBC | 54.0 / 58.3 / 58.3% | 56.9 ± 2.5 |
| 50-step waypoints + Eric's GCBC | 89.7 / 89.0 / 91.0% | 89.9 ± 1.0 |
| 50-step waypoints + latent prior where CEM plans | 97.7 / 97.0 / 96.7% | 97.1 ± 0.5 |
| Same, no CEM | 96.0 / 95.3 / 95.3% | 95.6 ± 0.4 |

| Comparison | Per-seed differences | Pooled paired (3 × 300) | Mean difference, 95% bootstrap CI over episodes |
|---|---|---|---|
| 50-step vs Eric's waypoints | +35.7 / +30.7 / +32.7 | 318 vs 21, p < 10⁻⁶⁰ | **+33.0 [29.2, 36.8]** |
| Latent prior vs Eric's GCBC prior | +8.0 / +8.0 / +5.7 | 77 vs 12, p < 10⁻¹¹ | **+7.2 [5.0, 9.4]** |
| CEM vs no CEM (latent prior) | +1.7 / +1.7 / +1.3 | 22 vs 8, p = 0.016 | **+1.6 [0.2, 2.9]** |

All three directions hold in every seed. CEM's contribution once the latent prior exists is small but, pooled over
seeds, real (+1.6 points).

**Image-only check: mixed-goal GCBC with nearest-frame goals** (batch V, `jobs_cudaV.txt`, written before the runs;
episodes 200–259, paired with batches R and S).

| Configuration (no latent policy) | Success | Paired |
|---|---|---|
| Eric's GCBC, task goal, full controller (`flowg50rt`) | 89.7% | |
| Mixed GCBC, task goal, full controller | 90.0% | vs Eric's 25 vs 24 |
| **Mixed GCBC, nearest-frame goal, full controller** (primary) | **91.3%** | vs Eric's 24 vs 19 (p = 0.54): not supported |
| Goals-within-50 GCBC, nearest-frame goal, full controller (batch S) | 94.3% | vs mixed + frames 16 vs 7 (p = 0.09) |
| Mixed GCBC alone, task goal / nearest-frame goal | 73.0% / 75.7% | 41 vs 33 (p = 0.42) |
| Goals-within-50 GCBC alone, nearest-frame goal (batch S) | 78.3% | vs mixed + frames 54 vs 46 |
| *Latent prior where CEM plans (`flowg50latplan`)* | *97.7%* | *vs mixed + frames 23 vs 4* |

- Nearest-frame goals do not help the mixed GCBC, unlike the goals-within-50 GCBC (77% → 94% in the full controller).
  A policy half-trained on far goals still uses a near goal image less.
- In the full controller the mixed GCBC is no better than Eric's on these episodes (90.0% vs 89.7%; 92.0% vs 89.7% on
  episodes 260–319, both n.s.).
- The best image-only system remains the goals-within-50 GCBC with nearest-frame goals (94.3%), 3.4 points below the
  latent prior (97.7%).
- Nearest-frame retrieval needs data covering the scene; it is a diagnostic, not a general method (SPTM/SoRB-style).

**Caveats:**
- The non-seeded rows above are one CEM seed each; the seeds table covers the four main configurations only.
- The Eric-guess gate result was exploratory and should be confirmed on new episodes with a threshold sweep.
- The gate's extra predictor call is not counted in "iterations" (1 call vs 300 per iteration).

## Update 7: why the latent policy works — replication, mechanism and the "chase near goals" principle (300 new episodes)

**Setup.**
- All runs are on episodes 200–259 (blocks 200/220/240), which had never been used before. Jobs: `jobs_cudaR.txt`
  (pre-registered replication), `jobs_cudaR2.txt` (arm/gripper split), `jobs_cudaR3.txt` (no-CEM runs and per-replan
  logging), `jobs_cudaS.txt` (gripper and near-goal-frame diagnostics). All were written before their runs.
- New controller options (`closed_loop_budget.py`, md5 1d691799 for batch S):
  - `--latent-policy-dims all|arm|gripper`;
  - `--no-cem` (execute the starting guess where CEM would run);
  - `--held-grip-close` (pin the gripper to full close while "held" fires);
  - `--policy-goal expert|nn` with `--policy-goal-k`: give the image GCBC the scripted expert's frame k steps ahead
    (privileged, diagnostic) or the dataset frame nearest the first flow waypoint (`build_nn_bank.py`, 200k
    play-dataset frames);
  - per-replan logs: `dprior`, `c_prior`, `grip_prior`, `grip_exec`.
- Independent code review, by a separate agent not told the conclusions:
  - no simulator, expert or oracle information in any decision;
  - the compared configurations differ only in the latent-policy options;
  - identical episodes and success criterion;
  - `train_latent_policy.py` uses only the play data, with correct indices.
  - Two equivalent reruns of the baseline split 54/54 on discordant episodes, so 77 vs 9 is far outside rerun noise.
- Second latent policy (`--seed 1`): `ckpt/own_lewm/latent_policy_offset5_seed1.pt`, md5 17849c44….

| Configuration (300 new episodes, 50-step waypoints) | Success | Steps/episode | Paired |
|---|---|---|---|
| Baseline: Eric's GCBC guesses (`flowg50rt`) | 89.7% | 97 | |
| Baseline rerun with today's code + logging | 90.3% | 98 | vs baseline 25 vs 23 (code version irrelevant) |
| **Latent-policy guesses where CEM plans (`flowg50latplan`)** | **97.7%** | 72 | **vs baseline 26 vs 2, p = 3 × 10⁻⁶** (pre-registered) |
| Same, latent policy trained with seed 1 | 97.0% | 71 | vs baseline 28 vs 6; vs seed 0: 5 vs 7 |
| Arm dims from the latent policy, gripper from the GCBC | 96.7% | 76 | vs baseline 26 vs 5 |
| Gripper from the latent policy, arm dims from the GCBC | 91.7% | 95 | vs baseline 20 vs 14 (p = 0.39) |
| Baseline + gripper forced closed while held | 86.0% | 101 | vs baseline 21 vs 32 (p = 0.17) |
| Latent guesses + gripper forced closed while held | 96.7% | 71 | vs latplan 3 vs 6 |
| CEM with no policy samples (`--policy-frac 0`) | 92.3% | 90 | vs baseline 23 vs 15 (p = 0.26) |
| **Latent guess executed directly, no CEM (`--no-cem`)** | **96.0%** | 73 | **vs latplan 2 vs 7 (p = 0.18)** |
| Eric's GCBC guess executed directly, no CEM | 15.0% | 192 | vs baseline 4 vs 228 |

Per-replan logs: the world-model cost of the starting guess vs the chunk CEM picked, medians over planning replans.

| Guess from | Phase | Cost of the guess | Cost of the pick | Distance moved (z-scored) | Gripper guess / executed |
|---|---|---|---|---|---|
| Eric's GCBC | near | 6.05 | 0.36 | 1.60 | +0.14 / +0.21 |
| Eric's GCBC | held | **206.8** | 4.09 | 2.60 | +0.42 / +0.42 |
| Latent policy | near | 1.30 | 0.18 | 1.34 | +0.32 / +0.32 |
| Latent policy | held | 4.23 | 0.48 | 1.08 | +0.43 / +0.43 |

The image policy chasing near goal frames, on the same 300 episodes:

| Policy | Alone, task goal | Alone, expert frame 5 / 25 ahead (privileged) | Alone, nearest-dataset-frame goal | Full controller, nearest-frame goal |
|---|---|---|---|---|
| Eric's GCBC (goals anywhere) | ~15–21% | 19.3% / 23.0% | 10.3% | 90.7% (vs baseline 24 vs 21) |
| GCBC trained with goals within 50 | ~70% | **89.0% / 91.0%** | **78.3%** | 94.3% (vs baseline 24 vs 10; vs latplan 3 vs 13) |

Offline (`diag_goaldist.py`, results in `results/compute_cuda/diag_goaldist.txt`). Median squared error of the mean
waypoint against the true z_{t+5}, by distance to the goal latent, with the true goal / a random wrong goal. Copying
the current latent gives an error of 16–19.

| Goal distance (steps) | Eric's waypoint model | Goals-within-50 model |
|---|---|---|
| 5–25 | 2.7 / 2.8 | 1.9 / 8.6 |
| 25–50 | 2.9 / 2.9 | 2.2 / 9.2 |
| 50–100 | 2.2 / 2.3 | 4.6 / 7.2 |
| 100–200 | 2.2 / 2.1 | 7.4 / 6.9 |
| 200–400 | 2.6 / 2.6 | 8.5 / 8.9 |
| 400–800 | 1.8 / 1.8 | 5.0 / 4.8 |

**Findings:**

1. **The 96% result is robust.**
   - It replicates on new episodes: 97.7% vs 89.7%, 26 vs 2, pre-registered.
   - It replicates with a second training seed (97.0%).
   - The current code reproduces both earlier configurations.
   - The independent review found no leak or pairing problem.
2. **The gain comes from the arm guesses, not the gripper.**
   - Arm dims alone give the full gain (96.7%).
   - The latent policy's gripper alone (91.7%) and a forced-closed gripper (86.0%) do not.
   - Gripper commands while held are nearly identical in both arms (about +0.42).
3. **The latent policy is essentially driving where CEM plans.**
   - Executing its guess with no CEM gives 96.0%, statistically indistinguishable from 97.7%.
   - The same with Eric's GCBC gives 15.0%.
   - While holding the cube, the GCBC's guess is 50× farther from the waypoint under the world model (206.8 vs 4.2).
     CEM has to move far from it (2.6) and sometimes fails, which is where the baseline's carry failures came from.
   - Removing policy samples altogether (92.3%) does not reach 97.7%, so the latent policy's guesses actively help,
     not just "the GCBC's guesses hurt".
4. **"Chase near goals, with models trained on near goals" explains every result.**
   - Eric's waypoint model ignores its goal at every distance (true and wrong goals give the same error).
   - Eric's GCBC cannot use even a perfect near goal (19–23%).
   - The GCBC trained on near goals, given near goal frames, reaches 89–91% with no world model and no planning, and
     78% with a deployable nearest-frame goal.
   - **Correction to Update 5:** test-time goals are not "hundreds of steps away" in the relevant sense. Our
     controller finishes in 70–100 steps, so the goal is within about 100 steps of competent action and keeps
     getting closer. The 50-step training window matches that; Eric's goals were drawn from up to ~1,000 steps of
     wandering play data.
5. **For adaptive compute, planning pays off in proportion to how poor the starting guess is.**
   - With poor guesses (Eric's GCBC) CEM is essential: 15% → 90%.
   - With good guesses (the latent policy) it adds ≤ 2 points.
   - The guess's world-model cost (`c_prior`) is a natural gate input: high → plan, low → execute the guess.
   - At 96% the best system is close to a pure hierarchical policy: flow waypoints, a waypoint-following inverse
     dynamics policy, and the GCBC in free space. It uses only LeWM's encoder, not its predictor.

**Caveats:**
- One CEM seed per configuration. 300 new episodes; differences of 2–4 points (e.g. no-CEM vs with CEM) are not
  resolved.
- The expert-frame runs use privileged information and are diagnostics only.
- The offline goal-distance test cannot judge usefulness for far goals: in play data the next 5 steps rarely head
  toward a goal hundreds of steps away.

## Update 6: which policy goes with the 50-step waypoints (CUDA, 600 test + fresh episodes)

**Setup.**
- Waypoints: the saved goals-within-50 checkpoint (`waypoint_flow_g50.pt`, md5 6b9954fc…). Baseline: the same
  controller with Eric's image GCBC (`flowg50rtpixfree10m32`, 88.4% over 900).
- Jobs: `jobs_cudaP.txt` (hypotheses written before any result), `jobs_cudaPb.txt` (one variant added after seeing a
  result, marked post hoc), `jobs_cudaQ.txt` (pre-registered confirmation on the untouched blocks).
- New code: `train_policy.py --goal-max` (as for the flow); `train_latent_policy.py` (an MLP on
  [z_t, z_goal, z_goal − z_t] → 5-action chunk, trained on every frame with the target z_{t+5}, i.e. inverse dynamics in
  LeWM latent space, 100k steps); `closed_loop_budget.py --latent-policy PATH [--latent-policy-where all|plan]`.
- Checkpoints (local, `ckpt/own_lewm/`): `policy_chunk5_g50.pt` (md5 ec744097…), `policy_chunk5_g0control.pt`
  (fab6cc18…), `latent_policy_offset5.pt` (76ac7813…).

| Controller (50-step waypoints unless "alone") | Test | Fresh | All 600 | Iters/replan | Paired vs baseline |
|---|---|---|---|---|---|
| Baseline: Eric's image policy | 89.3% | 88.0% | 88.7% | 6.4 | |
| Image policy retrained, same script, goal anywhere (control) | 87.0% | 87.7% | 87.3% | 6.1 | 44 vs 52, p = 0.48 |
| Image policy retrained with goals within 50 steps | 75.0% | 79.7% | 77.3% | 6.1 | 36 vs 104, p < 10⁻⁸ (vs control: 39 vs 99) |
| Latent waypoint-follower for every replan (CEM prior + hand-off) | 6.0% | 5.7% | 5.8% | 1.3 | 3 vs 500 |
| Latent waypoint-follower, no CEM | 4.0% | 4.7% | 4.3% | 0 | |
| **Latent policy as the CEM prior only where CEM plans; image policy for the hand-off** (post hoc) | **96.3%** | **95.3%** | **95.8%** | 5.95 | **47 vs 4, p < 10⁻⁹** |
| *Image policy alone, goals within 50 steps (no planning)* | *68.0%* | *72.7%* | *70.3%* | *0* | |
| *Image policy alone, same-script control* | *14.3%* | *9.0%* | *11.7%* | *0* | *goals-within-50 vs control: 371 vs 19* |
| *Eric's image policy alone (`fixed0`)* | *14.0%* | *16.0%* | *15.0%* | *0* | |

**Untouched blocks 140–199 (pre-registered in `jobs_cudaQ.txt` before any run on them): confirmed.**

| Controller | Untouched (140–199) | All 900 | Paired on untouched |
|---|---|---|---|
| Baseline: Eric's image policy | 88.0% | 88.4% | |
| **Latent policy as the CEM prior where CEM plans** | **96.3%** | **96.0%** | **27 vs 2, p = 1.6 × 10⁻⁶** |
| *Image policy alone, goals within 50 steps* | *69.7%* | *70.1%* | *vs Eric's policy alone (20.7%): 162 vs 15* |

On the untouched blocks the latent-prior controller fails 11 of 300 episodes (8 at the grasp, 3 in carry); tasks 1–5 at
100 / 97 / 100 / 95 / 90%; 5.9 iterations per replan; 73 steps per episode on average.

**Findings:**

1. **Near-goal training transforms the image policy on its own** (70.3% vs 11.7% for the same-script control, 371 vs
   19 paired), the same effect as for the waypoint model and as Zhou et al. 2026 (arXiv 2610.09247) report for GCBC.
   The far-goal policies grasp but stall in the carry (480 of 600 control episodes end in carry); the near-goal policy
   carries but grasps worse (109 of its 178 failures end at the grasp).
2. **But in the hierarchy the near-goal image policy hurts** (77.3% vs 87.3% for its control, primary test (a) of
   `jobs_cudaP.txt`, in the opposite direction). CEM and the waypoints already handle the carry, so its strength is
   redundant, while its weaker reach and grasp enter through the free-space hand-off and the CEM prior: 95 of its 136
   failures end at the grasp, vs 22 of 68 for the baseline.
3. **A latent waypoint-follower cannot drive on its own** (primary test (b): 5.8%). In free space the waypoints barely
   move: the median latent distance from the current state to the waypoint is 5 in free space vs 260 while holding
   (baseline replan logs), and with this policy 61–69 of every 100 episodes never get past the approach. Offline the
   policy is fine: on validation data its action error with the flow waypoint as target is 0.66 (0.59 with the true
   z_{t+5}; predicting the mean action gives 1.0), and fp32 vs bf16 latents make no difference. This is the mechanism
   behind the free-space hand-off of Update 4: in free space the waypoints carry little direction and the goal-image
   policy carries it.
4. **Used only where CEM plans, the latent policy is the best controller so far: 95.8%** (47 vs 4 paired). Task 5
   goes from 69% to 94% and task 4 from 82% to 91%; carry failures fall from 38 to 5; episodes end sooner (74 vs 97 steps
   on average) and use slightly fewer iterations (5.95 vs 6.4 per replan). Each replan's CEM proposals now come from a
   policy aimed at that replan's waypoint, not at the far task goal.

**Caveats:**
- The 95.8% variant was designed after seeing finding 3 (post hoc); it was then confirmed on the untouched blocks (above).
- One CEM seed and one training seed per policy. Both retrained image policies' validation losses bottom out at 200k of
  their 500k steps and then rise slightly (goals within 50: 0.303 → 0.316; control: 0.481 → 0.514). The 500k
  checkpoints were used, as for Eric's policy; earlier checkpoints were not tested.
- Same scope as Update 5: one environment, one task family.

## Update 5: goal-conditioned waypoints, 83–89% with no privileged information at run time (CUDA, 900 episodes)

![](../compute_cuda/fig_goalmax.png)

**What changed: one training argument.**

- Eric's waypoint flow model samples its hindsight goal uniformly from the rest of the play trajectory, which is about
  1,000 steps long (`train_waypoint_flow.py`, the `g = t + 1 + u * (end - t)` line).
- `--goal-max N` instead samples it uniformly from the next N steps of the same trajectory. Everything else is
  unchanged:
  - same data, architecture, 100k steps and EMA; one training seed; about 16 minutes on one RTX 4090;
  - the controller is the selected one from Update 4 (learned held, free-space hand-off, 32 averaged samples, K=10).
- The motivation came from Update 4:
  - In closed loop the waypoint goal decides the task (0.3% with another task's goal).
  - Offline, swapping the goal moves a single waypoint only slightly.
- A goal hundreds of steps away plausibly carries little information about the next 5 steps. The results below are
  consistent with that reading; they do not prove the mechanism.

Jobs:

- `jobs_cuda14.txt` (G): goals within 100 and 200 steps, test and fresh.
- `jobs_cuda16.txt` (I): repeat, K=20, no hand-off, policy-goal ablation, goals within 50.
- `jobs_cuda17a.txt` / `jobs_cuda17b.txt` (J):
  - a pre-registered test on untouched episodes 140–199;
  - a same-script retrain with `--goal-max 0` (the control for "one argument");
  - a second training seed.

**Saved checkpoint (goals within 50 steps):** `ckpt/own_lewm/waypoint_flow_g50.pt` (the checkpoint folder beside the repo, next to Eric's `waypoint_flow.pt`)
(not in git; 75 MB, md5 `6b9954fcec7af65d10d1538bbb4d233a`, step 100k, `goal_max=50`, seed 0). It is a re-run of the same
command (GPU training is not bit-reproducible, so it is not the file behind the 88.4% row). Re-evaluated on all 900
episodes with the same controller (`flowg50rtpixfree10m32` in `compact_cuda.json`) it scores **88.4%** (test 89.3, fresh
88.0, untouched 88.0; 6.4 iters/replan), identical overall to the original run: 54 episodes each way, 12% of episodes
disagree. The other retrained checkpoints were not copied off the pods. Retrain with:

```bash
python train_waypoint_flow.py --lewm lewm.pt --out runs/flow_g50 --goal-max 50 --seed 0
```

| Waypoint model (same controller) | Test (0–19, 40–79) | Fresh (80–139) | **Untouched (140–199)** | All 900 | Iters/replan |
|---|---|---|---|---|---|
| Eric's checkpoint (goal anywhere ahead) | 55.7% | 59.0% | 55.0% | 56.6% | 6.2 |
| Same script, `--goal-max 0` (control: Eric's goal distribution) | 52.0% | 49.3% | 54.0% | 51.8% | 6.2 |
| Goals within 200 steps | 72.0% | 69.7% | — | | 6.2 |
| **Goals within 100 steps** (pre-registered) | 85.0% | 80.7% | **83.0%** | **82.9%** | 6.3 |
| Goals within 100, second training seed | 81.7% | 79.0% | 78.0% | 79.6% | 6.3 |
| **Goals within 50 steps** | 89.0% | 89.0% | **87.3%** | **88.4%** | 6.5 |
| Goals within 25 steps | 84.7% | 86.7% | — | | 6.0 |
| Goals within 50, re-trained (the saved checkpoint) | 89.3% | 88.0% | 88.0% | 88.4% | 6.4 |
| *Goals within 100, no free-space hand-off (fixed K=10)* | — | *63.3%* | — | | *10* |
| *Goals within 100, K=20 where it plans* | — | *81.3%* | — | | *12.4* |
| *Goals within 100, policy given another task's goal* | — | *77.0%* | — | | *6.3* |
| *Goals within 100 / 200, waypoint model given another task's goal* | — | *0.0% / 1.3%* | — | | *6.0* |
| *Reference: expert waypoints + sim held + the same hand-off* | *67.0%* | *61.0%* | *61.7%* | *63.2%* | *6.8* |
| *Reference: policy alone* | *14.0%* | *16.0%* | *20.7%* | | *0* |

**Findings:**

1. **The pre-registered test passes.**
   - The test was fixed in `jobs_cuda17a.txt` before the goals-within-50 results were seen: goals-within-100 vs Eric's
     checkpoint on the untouched episodes 140–199. Result: 83.0% vs 55.0%, 96 vs 12 paired, +28.0, p < 0.001.
   - Goals within 50 steps, also put on the untouched blocks before its results were known, scores 87.3% there
     (107 vs 10).
   - Both beat tracking the scripted expert's path with the same hand-off by 21–26 points on the untouched blocks
     (81 vs 17 and 86 vs 9) and on the test blocks (+18, +22).
2. **It is the goal horizon, not the retraining.**
   - The same script with Eric's setting (`--goal-max 0`) reproduces his checkpoint's level: 51.8% vs 56.6% over 900,
     slightly lower (p = 0.017).
   - Against that control, goals within 100 steps gain +31.1 over 900 paired episodes (312 vs 32). A second training
     seed gives +27.8 (286 vs 36). The two seeds differ by 3.3 points (p = 0.035), so seed-to-seed spread is a few
     points.
3. **Nearer goals are better, so far monotonically.** Over the 600 test and fresh episodes: anywhere 57.3% →
   200 steps 70.8% → 100 steps 82.8% → 50 steps 89.0%.
   - 100 vs 200: 109 vs 37.
   - 50 vs 100: 71 vs 34, p < 0.001; on the untouched blocks 26 vs 13, p = 0.053.
   - It turns over below 50: goals within 25 steps scores 85.7% on test + fresh (vs 50: 36 vs 56, p = 0.047).
     Among 25/50/100/200, 50 steps is best.
4. **The remaining failures are on tasks 4 and 5.**
   - Tasks 1–3 are at 93–100%. Task 4 is at 68% / 63% and task 5 at 63% / 48% (test / fresh); before, task 5 was at
     13–20%.
   - Episodes ending in a carry failure fall from about 100 to about 40 per 300.
5. **Still goal-driven, and the policy's goal barely matters.** Given another task's goal, the retrained waypoints
   drive success to 0.0% (0 vs 242 paired; goals within 200: 1.3%). The policy given the wrong goal loses only 3.7
   points (p = 0.20).
6. **The free-space hand-off still matters with good waypoints** (+17.3 fresh, 70 vs 18; +15.2 pooled over two CEM
   seeds).
7. **K=20 still adds nothing** (+0.7, p = 0.89): the plateau at K=10 holds with the better waypoints too.

**Caveats:**

- **Seeds.** One CEM seed per row; two training seeds only for goals within 100 (3.3 points apart). The 50-step
  variant has one training seed.
- **Selection.** 50 steps is the best of four horizons tried, so its 89% on test + fresh is selected; its 87.3% on
  the untouched blocks is not.
  - The fresh blocks 80–139 were used to compare the 50/100/200 variants.
  - The untouched blocks 140–199 were run once, with the variants listed in `jobs_cuda17a.txt` (written before the
    50-step results were seen).
  - The 25-step variant was run only on test and fresh blocks.
- **Mechanism.** Why nearer goals help is not established. Plausibly, a goal within the next 50–100 steps says more
  about the next 5 steps.
- **Scope.** One environment and task family, and one flow architecture. The test-time goal is the task's final scene,
  which is often more than 100 steps away.

## Update 4: where to spend planning with learned waypoints, fresh episodes, and a methods audit (CUDA)

![](../compute_cuda/fig_flow_gates.png)

**Setup.**

- Every flow row uses 32 averaged samples of Eric's checkpoint unless marked otherwise. Update 5 replaces the checkpoint.
- Jobs:
  - `jobs_cuda8.txt`: calibration and repeats.
  - `jobs_cuda9.txt`: gates.
  - `jobs_cuda10.txt`: random control and fresh episodes.
  - `jobs_cuda11.txt`: fair references and the P3 replication.
  - `jobs_cuda12.txt`: horizon, history and compute variants.
  - `jobs_cuda13.txt`: goal ablations.
  - `jobs_cuda15.txt`: K = 20 / 30.
- Three primary tests (P1–P3) were fixed before the runs; everything else is exploratory.
- Fresh episodes 80–139 were never used for any choice.

**Calibration (episodes 20–39 only).** One fixed-K=10 run (`flowgrip10m32cal`) supplied the following. The exact commands
are at the top of `jobs_cuda9.txt`.

- **The spread threshold** (2.137): the median over replans of the 32 samples' spread (their mean squared distance
  from their mean). Spread is mostly a phase signal: it is above the threshold on 3% of free-space replans, 63% near
  the cube and 99% while holding.
- **Detectors on 32-sample latents** (logistic regression on the 192-d latent alone; 25 held-out calibration episodes):
  - `held_clf_m32.pt` (cube in hand): AUROC 0.996.
  - `free_clf_m32.pt` (privileged phase "free": cube neither near the gripper nor held): AUROC 0.985. It fires falsely
    on 4.2% of non-free replans and misses 11.5% of free ones.
  - When the free detector fires, the controller skips CEM and executes the policy's chunk (the **free-space
    hand-off**, `--rule lost_learned --lost-clf free_clf_m32.pt`).

**Test episodes (blocks 0, 40, 60; 300 paired episodes):**

| Controller | Success | Iters/replan | Paired comparison |
|---|---|---|---|
| Fixed K=10, sim held (two runs) | 42.7%, 44.3% | 10 | P1 (seed 1) vs 8 samples: 63 vs 42, p = 0.050 (fails the 3-test correction); pooled over seeds +7.8, p = 0.002 (post hoc) |
| Fixed K=3, sim held | 29.7% | 3 | K10 vs K3: +13–15, p < 0.001 |
| Random K=10 on 48.8% of replans, else K=3 | 40.3% | 6.42 | matched-compute control for P3 |
| **Spread gate: K=10 when spread > threshold, else 3** | **49.0%** | **6.41** | **P3: vs random 68 vs 42, p = 0.017** |
| Inverted spread gate | 34.3% | 6.70 | spread vs inverted: 78 vs 34, p < 0.001 |
| Privileged phase gate (10 / 10 / 3) | 47.7% | 6.85 | spread vs phase: 55 vs 51, p = 0.77 |
| Learned held, fixed K=10 | 46.7% | 10 | vs sim held (pooled): +3.2, p = 0.30 |
| **Learned held + free-space hand-off** (two runs) | **55.7%, 57.7%** | **6.2** | vs learned held K=10: 70 vs 43, p = 0.014 |
| same, K=20 where it plans | 62.3% | 12.5 | +5.7 vs both K=10 runs pooled, p = 0.04 (fresh: +1.2, p = 0.74) |
| same, K=30 | 58.0% | 18.6 | +1.3 pooled, p = 0.71 |
| same, 16 samples | 52.3% | 6.2 | −4.3 pooled, p = 0.14 |
| same, CEM plans 2 blocks (costs on the 5- and 10-step waypoints) | 44.7% | 5.95 | **−12.0 pooled, p < 0.001** |
| same, LeWM given the real 3-frame context | 57.3% | 6.2 | +0.7 pooled, p = 0.86 |
| *Expert waypoints + sim held, K=10* (two runs) | *56.3%, 52.3%* | *10* | |
| *same, 2-block plan / 3-frame context* | *55.7% / 55.0%* | *10* | *−0.7, p = 0.92 / −1.3, p = 0.72* |

**Fresh episodes (blocks 80, 100, 120; 300 paired episodes):**

| Controller | Success | 95% CI | Iters/replan | Comparison |
|---|---|---|---|---|
| Policy alone | 16.0% | 12.3–20.6 | 0 | |
| Expert waypoints + sim held, K=10 | 52.0% | 46.4–57.6 | 10 | |
| Expert waypoints + sim held + lost fallback / oracle recovery | 54.0% / 56.7% | | 7.4 / 10 | |
| **Expert waypoints + sim held + the same free-space hand-off** | **61.0%** | 55.4–66.3 | 6.9 | vs K=10: 60 vs 33, p = 0.007 (one run per arm, fresh only) |
| Spread gate (sim held) | 44.7% | 39.1–50.3 | 6.4 | **P3 replicated: vs random 66 vs 36, p = 0.004** |
| Random allocation, matched compute | 34.7% | | 6.5 | all 600: spread vs random 134 vs 78, p < 0.001 |
| Learned held, fixed K=10 | 43.3% | 37.8–49.0 | 10 | |
| **Learned held + free-space hand-off** (two runs) | **59.0%, 56.7%** | 53.4–64.4 (seed 0) | 6.2 | vs fixed K=10: 83 vs 36 (seed 0), 72 vs 32 (seed 1); pooled +14.5, p < 0.001 |
| same, free space from the privileged phase instead of the detector | 58.3% | | 6.3 | 47 vs 49, p = 0.92 |
| same, K=20 where it plans | 59.0% | | 12.2 | 53 vs 53, p = 1.0 |
| same, **waypoint model given the next task's goal** | **0.3%** | | 6.2 | **0 vs 176** |
| same, policy given the next task's goal | 52.7% | | 6.2 | 36 vs 55, p = 0.06 |

**Findings** (two independent reviews checked the code, pairing, leakage and the wording; corrections are folded in):

1. **The free-space hand-off is the most solid compute result.**
   - Letting the policy drive while the cube is neither near nor held, and planning only near and with it, raises
     success with learned waypoints (+15.7 fresh, 83 vs 36) and with expert waypoints (+9.0 fresh, 60 vs 33). It also
     cuts CEM iterations by 30–40%.
   - The learned free detector does as well as the privileged phase (58.3% vs 59.0%).
   - Why it works is only partly explained. The policy alone almost always grasps (231 of 300 test episodes reach
     carry and stop there), and planning toward a waypoint sometimes fails before the grasp (21 fresh episodes end at
     approach or grasp with fixed K=10, 10 with the hand-off). That accounts for about 11 of the 47 extra successes;
     most of the gain is fewer episodes stalling in carry (131 → 97), which is not yet understood.
2. **With the hand-off, learned and expert waypoints are not distinguishable:** 57.8% (two seeds) vs 61.0% on fresh
   episodes (−3.2 pooled, 95% CI about ±7, p = 0.34). Update 5 then moves well past both.
3. **P3 holds and replicates, but spread is a phase proxy.**
   - At matched compute, spending K=10 where the flow samples disagree beats random allocation: test 68 vs 42
     (p = 0.017, borderline after correcting for three primary tests), fresh 66 vs 36 (p = 0.004), all 600 134 vs 78.
   - It is no better than the privileged phase gate, and in success it matches fixed K=10 at 36% fewer iterations.
4. **No reliable gain from compute beyond K=10** (with Eric's checkpoint). Against both K=10 runs pooled, K=20 was +5.7
   on test (p = 0.04) but +1.2 on fresh (p = 0.74), +3.3 over all 600 (p = 0.18); K=30 gave +1.3 on test. K matters
   below 10 (K=3: −13 to −15), then plateaus.
5. **The 1-block plan is not the "one-step trap"** (the methods audit's main question), within what was tested.
   - The long horizon comes from the waypoints: up to 40 replans per episode (30 on average; fewer when episodes end
     early in success), each a 1-block CEM toward the waypoint 5 steps ahead. The per-replan compute decision is real: K=3 vs 10 and spread vs random both change outcomes.
   - LeWM's predictor is causal and trained with loss at every history position, so a 1-frame context is
     in-distribution. The official LeWM planner also starts from one frame (`jepa.py` rollout).
   - Feeding the real 3-frame context changes nothing (expert waypoints −1.3; flow +0.7; offline one-step error 0.474
     vs 0.443).
   - Planning 2 blocks against both flow waypoints hurts (−12.0, p < 0.001) and is neutral with expert waypoints. The
     second block gets no policy proposals, because the policy only sees the current image, so its larger 10-step
     error mostly adds noise to the choice of the first block. Eric's original 2-block comparison (12.8% vs 23%)
     points the same way. This tests this particular CEM (same sample budget, no proposals for block 2), not longer
     horizons in general.
6. **The learned waypoints carry the task, not the policy.**
   - Offline, swapping the goal moves Eric's averaged waypoint only slightly. Within single replans it is about 5% of
     the step overall and 15% while carrying, about the size of the policy's own goal sensitivity (17%).
   - In closed loop the waypoint goal is decisive. The waypoint model given the next task's goal drops success to
     0.3% (0 vs 176), while the policy given the wrong goal loses only 6 points (p = 0.06). The detectors never see the
     goal, and iterations, phases and held-detector errors are unchanged in the ablation. 285 of 300 ablated episodes
     end in carry (cube grasped and taken elsewhere). Final cube position is not logged, so reaching the other target
     is not shown. Every swapped target is at least 12.5 cm from the true one.
   - A small per-step bias compounds over 40 replans. This is what motivated Update 5.

**Caveats:**

- Most rows are single runs. A repeat moves a configuration by about ±2–4 points and disagrees on about 24% of
  episodes with expert waypoints and 31–37% with flow waypoints (the flow's own sampling adds noise).
- Paired seeds are not exact repeats: OGBench takes two unseeded random actions before rendering the goal image
  (found by the audit), so goal images differ slightly between runs of the same seed. This adds noise to the paired
  tests but does not bias them.
- The free-space hand-off was proposed after the lost fallback failed to replicate (P2). The fresh episodes are the
  unbiased check.
- Detector labels and the spread threshold come from simulator state on calibration episodes 20–39 only.
- Compute accounting counts CEM iterations only. The flow model runs 32 samples × 16 Euler steps at every replan,
  including hand-off replans. In flow mode the code still rolls out the scripted expert to log a diagnostic distance;
  no decision reads it.
- One environment, one task family.

## Update 3: Eric's learned waypoints in the full hierarchy (CUDA, 300 held-out episodes)

![](../compute_cuda/fig_flow.png)

Every run above used oracle waypoints from the scripted expert. These runs replace them with Eric's flow-matching
waypoint model ([`train_waypoint_flow.py`](../../train_waypoint_flow.py), checkpoint `waypoint_flow.pt`, step 100k),
conditioned on the latents of the last 3 replans and the goal latent, targeting the waypoint one block (5 steps) ahead.
Same 300 episodes and paired McNemar tests as before. Jobs: `jobs_cuda6.txt`, `jobs_cuda7.txt`, `jobs_cuda7c.txt`.
New options: `--waypoints flow`, `--flow`, `--flow-samples N` (average N flow samples into one waypoint).

| Controller (K = CEM iterations) | Success | 95% CI | Iters/replan | Paired comparison |
|---|---|---|---|---|
| Policy alone (reference) | 14.0% | 10.5–18.4 | 0 | — |
| Flow waypoints, 1 sample, plain CEM K=10 | 9.0% | 6.3–12.8 | 10 | episodes 0–19 at K=30: 9.0%, reproducing the README's 8% |
| + gripper fix (held from sim state) | 12.7% | 9.4–16.9 | 10 | vs plain: 30 vs 19, p = 0.15 |
| + gripper fix (held from contact sensor) | 16.7% | 12.9–21.3 | 10 | vs sim-held: 36 vs 24, p = 0.16 |
| 8 samples averaged, gripper fix (sim), K=10 | 34.0% | 28.9–39.5 | 10 | vs 1 sample: 77 vs 13, p < 0.001 |
| Same, repeat run (new CEM seed) | 37.3% | 32.1–42.9 | 10 | vs first run: 61 vs 51, p = 0.40 |
| 8 samples, gripper fix (sim), K=3 | 25.3% | 20.7–30.5 | 3 | K10 vs K3: 67 vs 41, p = 0.016; repeat K10 vs K3: 67 vs 31, p < 0.001 |
| 32 samples averaged, gripper fix (sim), K=10 | 42.7% | 37.2–48.3 | 10 | vs 8 samples: 66 vs 40, p = 0.015; vs repeat: 60 vs 44, p = 0.14 |
| 8 samples, learned held detector (latent only) | 34.7% | 29.5–40.2 | 10 | vs sim-held: 44 vs 42, p = 0.91 |
| **8 samples, learned held + learned lost** | **42.7%** | 37.2–48.3 | **7.4** | vs without lost: 61 vs 37, p = 0.02; vs policy alone: 109 vs 23, p < 0.001 |
| Oracle waypoints + learned held + learned lost (reference, Update 2) | 55.0% | 49.3–60.5 | 7.0 | vs the bold row: 71 vs 34, p < 0.001 |

**Findings:**

1. **The full hierarchy works with learned waypoints and no privileged information at run time: 42.7%.**
   - The bold row uses Eric's waypoints, a learned held detector and a learned lost fallback. It reads no simulator state
     and no expert path at run time (simulator labels are used only to train the two detectors, on calibration episodes
     20–39).
   - It is 3× the policy alone (14.0%) and 5× the original learned-waypoint result (8%), at 7.4 iters/replan.
   - It is still 12 points below the same stack with oracle waypoints (55.0%; 71 vs 34, p < 0.001). Waypoint quality
     remains the largest gap.
2. **Averaging flow samples is the key change.** 1 sample: 12.7%. 8 samples: 34.0% and 37.3% (two runs). 32 samples:
   42.7%. 8 vs 1 is decisive (77 vs 13). 32 vs 8 is significant against one 8-sample run (p = 0.015) but not the other
   (p = 0.14), so more averaging probably helps further, unconfirmed. Why it helps is not established. A plausible
   reading: a single sample is a noisy target that changes from replan to replan, and the mean is a steadier one. But a
   mean of samples can also fall between modes, and the evidence here is only the success rates.
3. **Planning compute matters more with learned waypoints.** K=3 vs K=10 with 8 samples: 25.3% vs 34.0% and 37.3%,
   significant against both K10 runs (p = 0.016, p < 0.001). With oracle waypoints the same comparison did not replicate
   (Update 1). With learned waypoints, adaptive compute has success to gain, not only cost to save.
4. **The gripper fix alone barely helps learned waypoints** (9.0% → 12.7%, p = 0.15). With single-sample waypoints
   most failures are carry failures (214 of 300 episodes reach carry and stop there), so the gripper is not the
   bottleneck until the waypoints are better.
5. **The held detector does not need the waypoint distance.** Trained on the latent alone (`--zonly`), held-out AUROC is
   0.989 vs 0.987 with log d_wp. In closed loop it matches the sim-state test (34.7% vs 34.0%; 44 vs 42).
6. **The lost fallback raised success here** (34.7% → 42.7%, p = 0.02) while cutting compute by 26%. This needs a
   repeat before it is relied on. Its label (free phase and off the expert path) is a heuristic with learned waypoints,
   and the detector is weak: held-out AUROC 0.868, missing 43% of labelled lost states. With about 16 paired tests in
   this update, one p = 0.02 can be chance.
7. **Diagnostic, not a quality metric.** Flow and oracle waypoints agree at the start of an episode (median squared
   distance 0.5–0.8 over the first 4 replans), then diverge. Even in successful episodes the robot is far from the
   expert path (median distance to the oracle waypoint 99 in free space, 349 while holding), so the oracle path is not
   a valid reference for "correct" waypoints after the first few steps.

**Caveats:** one environment, one task family. Tasks 4 and 5 (diagonal) stay hard for every controller (8–28%). The
flow sampling cost (16 Euler steps × N samples per replan) is not counted in iters/replan. Comparisons with the
README's 8% are exact only for the K=30 row (same episodes 0–19 and settings).

## Update 2: the gripper fix without simulator state (CUDA, 300 held-out episodes)

![](../compute_cuda/fig_deploy.png)

The gripper fix below (CEM plans the arm, the policy's gripper command is used while the cube is held) decided "held"
from the simulator's cube height. These runs replace that with signals a deployed robot has, and stack the learned lost
fallback on top. Same 300 episodes (0–19, 40–59, 60–79 × 5 tasks), same paired McNemar tests. Jobs:
`jobs_cuda4.txt`, `jobs_cuda5.txt`. New options: `--held-from {sim,contact,learned}` and `--held-clf`.

| Controller (K = CEM iterations) | Success | 95% CI | Iters/replan | Paired comparison |
|---|---|---|---|---|
| Gripper fix, held from sim state (from before) | 56.3% | 50.7–61.8 | 10 | — |
| Same config, repeat run (new CEM seed) | 52.3% | 46.7–57.9 | 10 | vs above: 30 vs 42, p = 0.19 |
| Held from the gripper contact sensor | 45.0% | 39.5–50.7 | 10 | vs repeat: 34 vs 56, p = 0.03 |
| **Held from a learned detector (latent + distance to the oracle waypoint)** | **53.0%** | 47.3–58.6 | 10 | vs repeat: 48 vs 46, p = 0.92; vs first run: 35 vs 45, p = 0.31 |
| Contact + learned lost fallback | 54.3% | 48.7–59.9 | 6.6 | vs contact alone: 66 vs 38, p = 0.008 |
| Contact + learned lost fallback, K=5 | 49.0% | 43.4–54.6 | 3.4 | vs K=10 version: 39 vs 55, p = 0.12 |
| **Learned detectors only (held + lost)** | **55.0%** | 49.3–60.5 | **7.0** | vs repeat: 52 vs 44, p = 0.48; vs first run: 33 vs 37, p = 0.72; vs CEM K10 without the fix: 105 vs 17, p < 0.001 |

**Findings:**

1. **The noise floor is now measured on the gripper fix too.** The identical configuration with a different CEM seed
   scored 52.3% vs 56.3%, disagreeing on 24% of episodes. The best estimate for the sim-state gripper fix is the pooled
   ~54%. With 72 of 300 episodes disagreeing, a paired 95% interval on the difference is about ±5–6 points, so treat
   smaller gaps as unresolved.
2. **A learned "held" detector recovers the gripper fix, within the noise.**
   - It is a logistic classifier on the LeWM latent and log d_wp, the same recipe as the lost detector
     ([`train_lost_clf.py --label held`](../../train_lost_clf.py)). It was trained on calibration episodes 20–39 only
     (2,785 replans; 44% held).
   - Held-out AUROC is 0.987. In closed loop it fires falsely on 4.9% of non-held replans and misses 2.9% of held ones.
   - Success is 53.0%: level with the repeat run (48 vs 46) and 3 points under the first run (35 vs 45, p = 0.31). Both
     gaps are inside the ±5–6-point noise floor.
   - Its input includes log d_wp, the distance to the **oracle** waypoint, so it is not purely a pixel detector in these
     runs. With learned waypoints that input becomes the distance to the learned waypoint (Update 3).
3. **The contact sensor is a worse "held" signal than pixels.**
   - It reads contact force on one gripper pad, so it also fires when the pad touches the cube before the cube is
     lifted: in 202 of 300 episodes at least once.
   - Success falls to 45.0%, below both the repeat run (p = 0.03) and the learned detector (60 vs 36, p = 0.02).
   - Of the episodes the sim-state version solved and contact failed, 36 ended in carry (drops) and 16 in grasp. The
     mechanism is not isolated: early pinning during the grasp is the likely cause, but that is not shown.
   - Adding the lost fallback makes up the gap (54.3%). The fallback hands control to the policy in exactly the free-space
     states where false contacts start, but this explanation is also unverified.
4. **The controller with learned detectors is within noise of the privileged one, at 30% less compute.**
   - It reads no simulator state at run time: learned held, learned lost fallback, CEM K=10 otherwise. It still uses the
     oracle waypoints, and both detectors take the distance to the oracle waypoint as an input (see below).
   - It scores 55.0% at 7.0 iters/replan, vs 52.3–56.3% at 10 for the sim-state gripper fix. The paired difference is
     −1.3 points against the first run, with a 95% interval of about ±5.5: no detectable loss, not proof of equality.
   - It more than doubles the plain hierarchy (25.7%; 105 vs 17 episodes, p < 0.001).
5. **Cutting K to 5 under the same gates may lose a few points** (49.0% vs 54.3% at 3.4 vs 6.6 iters/replan, p = 0.12;
   not significant). This is consistent with the plateau at about 10 iterations. The compute saving comes from the fallback, not from a smaller K.

**What still uses privileged information:** the waypoints. They come from the scripted expert's rollout from the true
start state (oracle waypoints), as in every hierarchy run here. Through the waypoints, so does the detectors' log d_wp
input. The detectors' training labels also come from sim state, but only at training time. Replacing the oracle waypoints with Eric's learned waypoint model is the remaining step to a
fully deployable system.

## Update 1: CUDA confirmation and follow-ups (RTX 4090, 300 held-out episodes)

![](../compute_cuda/fig_cuda_results.png)

Everything below this section was run on a Mac (MPS). This section re-runs the key settings on CUDA: episodes 0–19,
40–59 and 60–79, 5 tasks each, 300 episodes, paired on the same seeds. It also tests the follow-ups the Mac results
pointed to. Data: [`../compute_cuda/compact_cuda.json`](../compute_cuda/compact_cuda.json) (per episode), analysed with
[`analyze_compact.py`](../../analyze_compact.py). Jobs: `jobs_cuda{1,2,3}.txt` via [`run_pod.sh`](../../run_pod.sh).

| Controller | Success | 95% CI | Iters/replan | vs K10 (wins vs losses, McNemar) |
|---|---|---|---|---|
| Policy alone | 14.0% | 10.5–18.4 | 0 | 28 vs 63, p < 0.001 |
| CEM K=10 (the README's 23% controller, which used K=30) | 25.7% | 21.1–30.9 | 10 | — |
| K=10, policy when lost (sim-state test) | 29.0% | 24.2–34.4 | 4.7 | 41 vs 31, p = 0.29 |
| K=10, policy when lost (learned detector, no sim state) | 30.3% | 25.4–35.8 | 4.7 | 43 vs 29, p = 0.13 |
| K=10, oracle recovery waypoints | 42.7% | 37.2–48.3 | 10 | 76 vs 25, p < 0.001 |
| **K=10, policy gripper while the cube is held** | **56.3%** | 50.7–61.8 | 10 | **107 vs 15, p < 0.001** |
| Gripper fix, K=3 | 48.7% | 43.1–54.3 | 3 | vs gripper K10: 38 vs 61, p = 0.03 |
| Gripper fix, K=5 | 53.7% | 48.0–59.2 | 5 | vs gripper K10: 38 vs 46, p = 0.45 |
| Gripper fix, K=20 | 50.7% | 45.0–56.3 | 20 | vs gripper K10: 39 vs 56, p = 0.10 |
| Gripper fix + policy when lost | 56.7% | 51.0–62.2 | 7.6 | vs gripper K10: 39 vs 38, p = 1.0 |
| Gripper fix + oracle recovery waypoints | 58.3% | 52.7–63.8 | 10 | vs gripper K10: 40 vs 34, p = 0.56 |

**Findings:**

1. **The hierarchy beats the policy alone on CUDA too** (25.7% vs 14.0%, p < 0.001).
2. **The biggest lever is the gripper, not compute.**
   - Taking the gripper command from the policy only while the cube is lifted, with CEM still planning the arm and
     everything else, more than doubles success: 25.7% → 56.3%.
   - Carry failures (drops) fall from 154 to 71 of 300.
   - The latent cost barely sees the gripper, so CEM perturbs it mid-carry and drops the cube. Pinning it only while
     held avoids the approach failures that pinning it always caused (Mac: 24% success, 75 approach failures).
3. **Compute still plateaus at about 10 iterations.** With the gripper fix: K3 48.7%, K5 53.7%, K10 56.3%, K20 50.7%.
   - K3 → K10 is probably a small gain, not a confirmed one: 38 vs 61 (p = 0.03) against the first K10 run, but 43 vs
     54 (p = 0.31) against its repeat (`gripheld10r1`, Update 2). With about 25 paired tests in this report, one p = 0.03
     is expected by chance. Beyond 10 gives nothing.
   - So there is little room for adaptive compute to gain success. Its value is saving compute.
4. **Policy fallback when lost: same success at about half the compute, now confirmed.**
   - Without the gripper fix: 29.0% vs 25.7% at 4.7 vs 10 iters/replan. The success gain is not significant, matching
     the Mac re-check.
   - **A learned detector works as well as the sim-state test** (30.3% at 4.7 iters/replan). It is a logistic
     classifier on the latent and log d_wp, trained on calibration episodes 20–39, with held-out AUROC 0.985 for the
     lost label. So the fallback is deployable.
   - With the gripper fix, robots get lost less often, so the saving shrinks to about 24% (7.6 iters/replan) at the
     same success.
5. **Oracle recovery waypoints work.** Re-running the scripted expert from the current state when lost
   (`--recover-waypoints`) lifts K10 from 25.7% to 42.7%. Recovery fired in 221 of 300 episodes, and 54 of those
   succeeded. This is a strong reference point for Eric's state-conditioned waypoints, not an upper bound: the recovery trigger is a
   fixed heuristic (free phase, distance threshold, at most one re-plan per 3 replans), and a learned model is not limited
   by it. On top of the gripper fix
   it adds little (58.3% vs 56.3%), because far fewer episodes get lost.
6. **The noise floor on CUDA is measured.** Re-running the identical K10 configuration, with per-episode seeding and
   deterministic kernels, gave 29% vs 27% on 100 episodes, agreeing on only 80 of 100 episodes. MuJoCo/EGL or GPU
   numerics still diverge after the first replan. Update 2 measures this more precisely on the gripper
   fix: a paired 95% interval on a difference is about ±5–6 points on 300 episodes. Treat smaller gaps as unresolved.

## Why redo it

- **The earlier sweeps had nothing to allocate across.** In the official one-segment protocol a "trajectory" is one
  planning call, so per-step allocation is meaningless there. The seg0 reach window is also solved in one block, and
  segment success plateaus at 3 iterations. In the hierarchy an episode has about 40 replans that cross
  approach, grasp, lift, carry and place, so allocation is finally a real question.
- **Differences under about 10 points on 100 episodes are noise here.** Closed-loop rollouts are chaotic: the same
  deterministic policy scores 12% on MPS, 19% on CPU and 20% on CUDA on the same seeds. Two CEM seeds at K = 10 score
  33% vs 32% on 100 episodes, but disagree on 27% of them. The README's 23% (hierarchy) vs 21.6% (policy alone) is
  inside this noise. All closed-loop numbers below therefore pool 200 held-out episodes and use exact paired McNemar
  tests on the same environment seeds.

## Setup

- **Model and controller:** `ckpt/own_lewm/{lewm.pt, policy_chunk5.pt}` and the `cem_mix` planner from
  `eval_hierarchical.py`. Each iteration draws 300 samples: 200 around the policy chunk (std 0.3), redrawn every
  iteration, and 100 from the CEM distribution. The top 30 are kept. The executed block is the argmin of the last
  iteration.
- **Seeds:** episode seed = task × 1000 + episode, as in the team's scripts. Calibration uses episodes 20–39, the
  test uses 0–19 and 40–59 (5 tasks × 40 = 200 episodes), and fresh validation uses 60–79.
- **Hardware:** a local Mac on MPS. Absolute numbers differ from CUDA (see noise above). Comparisons are within this
  setup.

Two experiments:

1. **[`compute_hops.py`](../../compute_hops.py): one block from expert states, counterfactual budgets.** These are the
   same hops, phase labels and success test as `phase_hops.py`: cube within 1 cm and end effector within 2 cm of the
   expert 5 steps later. The script checks against `phase_hops` (task 1, eps 0–9): the same 172 hops, phases agree
   172/172, policy outcome agrees 166/172.
   - One 30-iteration CEM run per hop gives every budget K ≤ 30 as its first K iterations. Each distinct block is
     executed once from an exact MjData snapshot (restore error < 1e-9).
   - Data: 1,301 hops from 95 calibration episodes.
2. **[`closed_loop_budget.py`](../../closed_loop_budget.py): the 23% controller with a per-replan budget rule.**
   - Rules: fixed K, a privileged phase gate, early stopping on elite cost, a gate on the latent distance to the
     waypoint d_wp = ‖z₀ − z_wp‖², random allocation (the matched-compute control), best-of-N without refit, and
     two variants added after looking at failures (below).
   - Compute is reported as **mean CEM iterations per replan**, not per episode. Successful episodes end early, so
     per-episode compute would make a better controller look cheaper for free.

Analysis: [`analyze_compute_hops.py`](../../analyze_compute_hops.py), [`analyze_closed_loop.py`](../../analyze_closed_loop.py),
figures: [`plot_compute.py`](../../plot_compute.py).

## Results

### 1. One block from expert states: compute pays off in carry and lift, not in approach

![](fig_phase_compute.png)

| Phase (n) | Policy | K1 | K3 | K10 | K30 |
|---|---|---|---|---|---|
| Approach (474) | 59.9 | 70.0 | 69.2 | 63.1 | 58.0 |
| Grasp (64) | 60.9 | 62.5 | 82.8 | 93.8 | 85.9 |
| Lift (95) | 31.6 | 56.8 | 64.2 | 74.7 | 91.6 |
| Carry (573) | 16.4 | 33.9 | 47.1 | 67.2 | 74.5 |
| Place (95) | 94.7 | 89.5 | 97.9 | 95.8 | 100 |
| All (1,301) | 41.3 | 54.2 | 61.9 | 69.6 | 72.2 |

- **Approach gets worse with more compute** (−6.1 points from K3 to K10, 95% episode-bootstrap CI [−8.9, −3.4]).
  **Carry keeps improving up to K30.**
- **CEM refitting is what helps.** Best-of-N with the same rollouts but no refit plateaus at about 53% overall
  (carry about 34%). Plain CEM without policy proposals is far worse (40% at K10) and exploits the model: its true
  latent cost is 6–9× its predicted cost, while mix300's model error stays flat in K.
- **Decision-time signals predict where compute helps** ("K30 succeeds where K1 fails", base rate 25%):

  | Signal | AUROC |
  |---|---|
  | Cost after 1 iteration | 0.82 |
  | Policy-chunk cost | 0.79 |
  | d_wp | 0.77 |
  | Privileged "cube held" | 0.67 |
  | Elite spread | 0.57 |

- **Offline, a d_wp tertile schedule beats fixed budgets.** K = 1/3/10 by bin reaches 69.4% at 4.7 iters/hop vs 63.9%
  for fixed K5. The per-hop oracle ceiling is 83.2% at 7.3 iters/hop.

### 2. Closed loop: the hop calibration does not transfer

![](fig_closed_loop_pareto.png)

200 held-out episodes per row, except where n says otherwise. p is an exact McNemar test vs the reference named in
the column.

| Rule | Success | 95% CI | Iters/replan | Paired test (wins vs losses) |
|---|---|---|---|---|
| Policy alone (K0) | 16.5% | 12.0–22.3 | 0.00 | vs K10: 23 vs 44, p = 0.01 |
| Fixed K1 | 9.5% | 6.2–14.4 | 1.00 | vs K10: 7 vs 42, p < 0.01 |
| Fixed K2 | 13.5% | 9.4–18.9 | 2.00 | vs K10: 9 vs 36, p < 0.01 |
| Fixed K3 | 16.0% | 11.6–21.7 | 3.00 | vs K10: 13 vs 35, p < 0.01 |
| Fixed K5 | 14.0% | 9.9–19.5 | 5.00 | vs K10: 15 vs 41, p < 0.01 |
| Fixed K8 | 24.5% | 19.1–30.9 | 8.00 | vs K10: 20 vs 25, p = 0.55 |
| **Fixed K10** (reference) | 27.0% | 21.3–33.5 | 10.00 | — |
| Fixed K10, CEM seed 2 | 27.0% | 21.3–33.5 | 10.00 | vs K10: 23 vs 23, p = 1.00 |
| Fixed K20 | 27.0% | 21.3–33.5 | 20.00 | vs K10: 22 vs 22, p = 1.00 |
| Fixed K30 | 25.5% | 20.0–32.0 | 30.00 | vs K10: 24 vs 27, p = 0.78 |
| Fixed K10, execute best-so-far | 26.5% | 20.9–33.0 | 10.00 | vs K10: 27 vs 28, p = 1.00 |
| Best-of-N K10, no refit | 11.5% | 7.8–16.7 | 10.00 | vs K10: 5 vs 36, p < 0.01 |
| Phase gate 10/3/1 (privileged) | 19.5% | 14.6–25.5 | 1.99 | vs random p=.11: 30 vs 9, p < 0.01 |
| Random 1 or 10, p = 0.11 | 9.0% | 5.8–13.8 | 2.01 | vs K2: 9 vs 18, p = 0.12 |
| d_wp gate 1/3/10 | 25.0% | 19.5–31.4 | 7.65 | vs random p=.74: 30 vs 17, p = 0.08 |
| Random 1 or 10, p = 0.74 | 18.5% | 13.7–24.5 | 7.81 | vs K8: 20 vs 32, p = 0.13 |
| Random 1 or 10, p = 0.40 | 13.5% | 9.4–18.9 | 4.64 | vs K5: 17 vs 18, p = 1.00 |
| d_wp gate 3/5/20 | 27.0% | 21.3–33.5 | 15.70 | vs K20: 26 vs 26, p = 1.00 |
| Early stop on elite cost, best-so-far | 30.0% | 24.1–36.7 | 18.17 | vs K20: 28 vs 22, p = 0.48 |
| K10, policy when lost (privileged) | 35.5% | 29.2–42.3 | 4.96 | vs K10: 36 vs 19, p = 0.03 |
| K10, gripper from policy | 24.0% | 18.6–30.4 | 10.00 | vs K10: 29 vs 35, p = 0.53 |

What this shows:

- **Compute matters, but plateaus at 10.** K = 1–5 is no better than the policy alone (K1 is significantly worse,
  9.5% vs 16.5%). K = 10, 20 and 30 all give 25.5–27%. The one-block hops predicted steady gains up to 30.
- **Allocation beats random allocation, but nothing beats a fixed budget at matched compute.**
  - The privileged phase gate (10 iterations when the cube is lifted, 3 near it, 1 otherwise) gets 19.5% at 2.0
    iters/replan. Spending the same compute at random gets 9.0% (p = 0.001), and fixed K2 gets 13.5% (p = 0.06). But
    it is not distinguishable from the policy alone (16.5%, p = 0.53).
  - The d_wp gate calibrated on hops (1/3/10) ran at 7.7 iters/replan, not the 4.7 the hops predicted. It got 25.0%:
    level with fixed K8 (24.5%), and better than random allocation at the same compute (18.5%, p = 0.08).
  - Early stopping on elite cost gets 30.0% at 18 iters/replan, level with fixed K20 (27%, p = 0.48).
  - **Mixing shallow and deep plans at random is never better than a fixed budget at the same mean** (9.0 vs 13.5,
    13.5 vs 14.0, 18.5 vs 24.5). One shallow block at the wrong moment can drop the cube or miss the grasp. So the
    gates plausibly beat random by not spending shallow blocks during manipulation, not by finding states where extra
    compute pays.
- **Why the calibration fails: failed episodes spend most of their replans lost.** In fixed K10, failed episodes run
  all 40 replans and successes about 14. So 89% of replans (and of planning compute) come from failed episodes, and
  87% of those are in free space: cube not lifted, end effector more than 5 cm from it, d_wp around 390 vs a hop
  median of 16.
  - The waypoint index only moves forward along the expert path. After a missed grasp or a drop (100 of 146
    failures had lifted the cube first), the waypoint asks for a carried cube that is lying on the table.
  - **No failed episode under fixed K10 ever lifted the cube again** after first getting lost (0/146). Only 1 of 54
    successes ever passed through such a state.
  - A d_wp gate calibrated on expert states therefore spends its top budget on hopeless replans.
- **Low-budget CEM breaks grasping.**
  - "Furthest phase = grasp" (touched the cube, never lifted it) is 2/200 for the policy alone but 20–41 for every
    CEM setting.
  - In the hop data, CEM changes the gripper command during approach (12% of K1 hops have gripper-opening error
    above 0.1, vs 4% for the policy) and during carry (6–12%, vs 0%). The latent cost barely sees the gripper at
    64 px when it is not touching anything.

### 3. Two variants motivated by the failures

- **Policy fallback when lost (`--rule lost`).**
  - The rule uses K = 10, but executes the policy chunk instead of planning when the robot is lost: privileged
    phase free and d_wp > 100.
  - The threshold was picked from the fixed-K10 logs of the test episodes (any value from 50 to 300 separates
    successes from failures there). So it was re-checked on fresh episodes 60–79, run only once:

    | Episodes | Fixed K10 | Lost fallback | Iters/replan (fallback) | Paired |
    |---|---|---|---|---|
    | 0–19, 40–59 (threshold chosen here) | 27.0% | 35.5% | 5.0 | 36 vs 19, p = 0.03 |
    | 60–79 (fresh) | 25.0% | 26.0% | 4.4 | 12 vs 11, p = 1.0 |
    | All 300 | 26.3% | 32.3% | 4.75 | 48 vs 30, p = 0.054 |

  - **The compute saving replicates: same or better success at about half the iterations.** The success gain does
    not clearly replicate. Read it as "no loss at half the compute", with a possible gain that needs more episodes.
  - **The mechanism does replicate.** The goal-conditioned policy re-grasps from wherever the cube is, which
    waypoint tracking cannot. Successes that passed through a lost state: 18/71 and 6/26 with the fallback, vs 1/54
    and 1/25 under fixed K10. No fixed-K10 failure ever lifted the cube again once lost (0/146 and 0/75).
- **Gripper taken from the policy (`--policy-gripper`; CEM searches arm motion only).**
  - Result: 24.0% vs 27.0% (p = 0.53), so no gain overall.
  - But the failure profile flipped. Carry failures fell from 97 to 24, and approach failures rose
    from 19 to 75, likely because the policy closes the gripper on its own schedule, while CEM's arm is not yet at the cube.
  - Taking the gripper from the policy only while the cube is held is the obvious next test.

## Caveats

- **Hop success is a proxy.** It scores matching the expert pose 5 steps later, not grasp quality. It missed CEM's
  closed-loop grasp failures and overstated the value of compute beyond K10.
- **Look at the fresh block before the headline.** The first-pass lost-fallback gain (+8.5 points) shrank to +1 on
  fresh episodes, a reminder of how noisy single 200-episode comparisons are here.
- **The waypoints are oracle.** Both the lost state and its fix depend on the expert-path waypoints. With
  state-conditioned recovery waypoints (README next step 1) the picture may change.
- **The phase gate and the lost gate use privileged sim state** (cube height, end-effector-to-cube distance). They
  show what a gate could gain. Learned pixels-only versions of the lost and held gates now match them (Updates 1–2);
  the phase gate itself has no learned version.
- **The noise floor is high.** Torch is seeded once per run, not per episode, and MPS kernels are not
  deterministic. So configurations are paired on environment seeds only, and even the same configuration diverges
  after the first replan. Treat differences under about 8 points on 200 episodes as unresolved.
- **The papers the literature subagent cited from 2026** (for example 2610.28011 on elite-cost stalls) were not
  verified.

## Next steps

Done since the first draft (see the CUDA update at the top): the learned lost detector, the gripper gated by phase,
oracle recovery waypoints, per-episode seeding, and the CUDA confirmation.

1. ~~Make "held" non-privileged~~: done (Update 2). A pixels-only detector recovers the fix; the contact sensor
   does not.
2. **Eric's learned recovery waypoints.** The oracle version shows recovery is worth +17 points on its own. Once
   learned state-conditioned waypoints exist, plug them in through the same hook (`expert_from_here`) and compare.
3. **Adaptive compute, re-scoped:** with success flat beyond 10 iterations, the remaining value is cutting compute.
   - Lost fallback plus a cheap-signal gate (cost after 1 iteration, AUROC about 0.8).
   - Target: gripper-fix success at well under 10 iters/replan.
4. **Noise:** the same configuration re-run disagrees on 20–24% of episodes even on CUDA, and the gripper-fix repeat
   moved 4 points. Use 2–3 repeats per configuration for any claim under about 5–8 points.
5. ~~Learned waypoints + the learned gates~~: done (Update 3): 42.7% with no privileged information at run time.
6. ~~Better learned waypoints~~: done (Update 5). Hindsight goals from the next 50–100 steps take the deployable
   controller from 57% to 83–89% over 900 episodes, above expert waypoints (63%).
7. ~~Adaptive compute with learned waypoints~~: done (Update 4). Plan near and with the cube and hand free space to
   the policy (+15 to +17 points at 30–40% less compute). Flow-sample spread beats random allocation but not the phase
   label. Nothing is gained above K=10.
8. **Goal horizon.** 50 steps was best of 25/50/100/200. Next: 2–3 training seeds at 50, and a geometric goal
   distribution.
9. **Tasks 4 and 5** (the diagonal tasks) hold most of the remaining failures. Look at where those episodes fail with
   the retrained waypoints.
10. **Real compute.** The flow model runs 32 samples × 16 Euler steps at every replan, including hand-off replans.
    Measure fewer samples or steps, and skip sampling while the policy drives.
11. **Share the checkpoint.** The goals-within-50 checkpoint is saved locally (`ckpt/own_lewm/waypoint_flow_g50.pt`,
    verified at 88.4% over 900 episodes). Upload it to the HF repo.
12. **Policy goal horizon.** The GCBC policy still samples goals from the whole remaining trajectory, and it barely uses
    its goal (wrong goal: −4 to −6 points). Zhou et al. 2026 (arXiv 2610.09247) show far relabelled goals hurt GCBC on
    OGBench. Try (a) `train_policy.py` with near goals, (b) a policy on latents that takes the t+5 waypoint as its goal.
13. **Related work to cite.** Goal horizon: Zhou et al. 2026 (2610.09247; same effect for GCBC with oracle subgoals),
    HIQL (2307.11949), OGBench (2410.20092). Planning compute: Zhang et al. 2026 (2610.28011; CEM depth control on
    LeWM incl. Cube), Labiosa & Hanna 2026 (2607.16421; when to plan vs. act reactively), HYDRA / PLANRL /
    Coarse-to-Fine IL (opposite role split from our hand-off), LePlanner (2609.13845).
    Added after Update 7 (abstracts verified):
    - Latent inverse-dynamics policies replacing CEM on LeWM-style world models: GC-IDM (2605.08732; 100–130× cheaper
      than CEM) and HIJP (2610.23615; search-free). Both use LeWM's easier 50-step, near-goal Cube protocol.
    - Subgoals + inverse dynamics: UniPi (2302.00111), AVDC (2310.08576), Decision Diffuser (2211.15657), HDFlow
      (2605.04525).
    - Retrieval of real frames as waypoints: SPTM (1803.00653), SoRB (1906.05253).
    - Gating planning on the policy's proposal: Gao et al. (2610.37196; learned failure readout, the closest precedent
      for a guess-cost gate), Fast-TD-MPC (2609.32591), AdaReP (2606.23079), SPOWL (2506.04828).
    - Caution: latent-distance scores are "informative but unreliable" for ranking actions (Zhang & Li, 2609.05461).
    - Defensible novelty:
      - on the official long-horizon tasks, a phase split (goal-image GCBC in free space + a latent waypoint follower
        near the cube and while carrying), where neither works alone;
      - CEM adds ≤ 2 points once the follower exists;
      - disagreement gating reduces to phase gating;
      - the offline goal-blindness of a generator trained on far goals (extends Zhou et al. 2026 to generators).

## Files

- `compute_hops_ep20-39.json`, `*_analysis.{json,txt}`: hop study (calibration episodes).
- `cl_<config>_ep<a>-<b>.json`: closed-loop runs with the full per-replan log.
- `closed_loop_summary.json`: the table above.
- `../../logs_local/`: run logs.
- `../compute_cuda/compact_cuda.json`: CUDA runs, per episode (seed, success, replans, iterations, furthest phase,
  recoveries).
- `../compute_cuda/lost_clf.pt`: the learned lost detector.
- `../compute_cuda/held_clf.pt`: the learned held detector (pixels only). The training latents
  (`lat_gripheld10_ep20.npz`) were not copied off the pod. Regenerate them with the first line of `jobs_cuda4.txt`.
- `../compute_cuda/fig_deploy.png`: Update 2 figure ([`plot_deploy.py`](../../plot_deploy.py)).
- `../compute_cuda/held_clf_flow.pt` (latent only, `--zonly`) and `../compute_cuda/lost_clf_flow.pt`: detectors for
  learned waypoints, trained on `lat_flowgrip10_ep20.npz` (not copied off the pod; regenerate with the first line of
  `jobs_cuda6.txt`).
- `../compute_cuda/fig_flow.png`: Update 3 figure ([`plot_flow.py`](../../plot_flow.py)).
- New options: `--waypoints flow --flow CKPT --flow-samples N` in `closed_loop_budget.py`; `--zonly` in
  `train_lost_clf.py`. Flow runs also log `d_or` (flow vs oracle waypoint) and `d_wp_or` per replan.
- `../compute_cuda/fig_cuda_results.png`: the CUDA figure.
- `../compute_cuda/fig_flow_gates.png`, `../compute_cuda/fig_goalmax.png`: Update 4 and 5 figures
  ([`plot_flow.py`](../../plot_flow.py)).
- `../compute_cuda/held_clf_m32.pt`, `../compute_cuda/free_clf_m32.pt`: the 32-sample held and free-space detectors
  (training commands at the top of `jobs_cuda9.txt`).
- New in Updates 4–5:
  - `closed_loop_budget.py`: `--rule spread | random`, `--spread-thresh`, `--spread-invert`, `--p-high`,
    `--horizon`, `--wm-history`, `--flow-goal`, `--policy-goal`. Defaults are unchanged; a unit test showed `plan()`
    bit-identical at defaults.
  - `train_waypoint_flow.py`: `--goal-max`.
  - `train_lost_clf.py`: `--label free`.
  - `calib_spread.py`.
- New `closed_loop_budget.py` options:
  - `--policy-gripper [always|held]`, `--held-from {sim,contact,learned}`, `--held-clf`
  - `--rule lost_learned --lost-clf`
  - `--recover-waypoints`
  - `--seed-per-episode`, `--deterministic`, `--save-latents`
- Detector training: [`train_lost_clf.py`](../../train_lost_clf.py).
- Reproduce one closed-loop run (local Mac):

  ```bash
  PY=python LEWM_REPO=/path/to/le-wm FIRST=0 ./run_cl.sh "lost10|--rule lost --iters 10 --lost-dist 100"
  ```
