# Results update for Eric: what changed in the hierarchy, and what to check next

> **Superseded for the report (2026-11-30).** Following Eric's framing, the final report is based on
> [`FINAL_REPORT_BRIEF.md`](FINAL_REPORT_BRIEF.md): image policy + learned waypoints + the score gate.
> The latent policy (sections 3a–3b below) is set aside in [`SIDE_RESULTS_latent_policy.md`](side_latent_policy/SIDE_RESULTS_latent_policy.md).
> The score gate has since been confirmed on new, pre-registered episodes (brief, section 5.5). This file is kept as a
> record.

Written for Eric (and his agent) by Shaurya's session, 2026-11-30. This file summarizes about a week of experiments on
top of Eric's hierarchy (LeWM + CEM + GCBC + flow waypoints, OGBench `visual-cube-single`).

**Only this document is pushed.** The code changes, job files, per-episode results (`compact_cuda.json`, 118
configurations), the long-form write-up (`own_lewm/results/compute/README.md`, Updates 1–8) and the new checkpoints are
still local on Shaurya's machine and will be shared separately.

## 0. Setup and how to read the numbers

- **Task:** the 5 official OGBench `visual-cube-single` tasks, 200-step episodes, 64×64 pixels. 20 episodes per task per
  "block", seeded per episode.
- **Episode blocks:**
  - test (0, 40, 60);
  - calibration (20; used only to fit detectors and thresholds);
  - fresh (80, 100, 120);
  - untouched (140, 160, 180; used once, for pre-registered tests);
  - new (200–319; added this week, never used for any choice before its runs).
- **Statistics:** every comparison is paired on identical episodes, with exact McNemar tests on discordant pairs
  ("a vs b" = episodes only a solved vs episodes only b solved).
- **Pre-registration:** hypotheses were written into the job files before each run; post hoc variants are labelled.
- **Hardware:** RTX 4090 pods.
- **Independent review:** a separate agent, not told the conclusions, found no leaks of simulator, expert or oracle
  information into decisions and no pairing bugs.

### Terms used below

| Term | Meaning |
|---|---|
| Free / near / held | Phase of each 5-step decision: cube not near the gripper and not held / gripper near the cube / cube in the gripper |
| Hand-off | In free space, skip CEM and execute the GCBC's chunk |
| Held detector, free detector | Logistic regressions on the 192-d LeWM latent, trained on calibration episodes 20–39. They replace simulator state, so the controller is camera-only. |
| Gripper fix | While "held" fires, CEM does not search the gripper value; it is copied from the starting guess |
| K | CEM iterations per decision (300 candidates per iteration; 2/3 are the policy's chunk + noise) |
| Latent policy | A new 3×512 MLP (0.83M params): input [z_t, z_target, z_target − z_t], output a 5-action chunk. Trained on every play frame with target z_{t+5} (inverse dynamics in LeWM latent space), 100k steps × batch 1024, about 4 minutes. |
| "latent prior where CEM plans" | The latent policy's chunk (aimed at the current flow waypoint) seeds CEM near the cube and while holding. Eric's GCBC still drives in free space (hand-off). |

## 1. Improving Eric's system without new models (test episodes 0/40/60, 300 episodes each)

Each row adds one change to the row above.

| Step | Success |
|---|---|
| Eric's GCBC alone (no planning) | 14.0% |
| Eric's full hierarchy: flow waypoints (1 sample), CEM K=10, GCBC proposals | 9.0% |
| + gripper fix (held from simulator state) | 12.7% |
| + average 8 flow samples per waypoint | 34.0% |
| + average 32 flow samples | 42.7% |
| held from the learned detector instead of the simulator (camera-only) | 46.7% |
| + free-space hand-off | 55.7% |
| + flow waypoint model retrained with goals within 50 steps (section 2) | 89.0% |
| + latent prior where CEM plans (section 3) | 96.3% |

## 2. The waypoint model's training goal horizon (the biggest single gain)

`train_waypoint_flow.py` gets a new flag, `--goal-max N`: the hindsight goal is drawn uniformly from the next N steps of
the same trajectory instead of the whole remaining trajectory (~1,000 steps). Nothing else changes (same data,
architecture, 100k steps, EMA). The controller is section 1's camera-only controller with the hand-off.

| Waypoint model | Test | Fresh | Untouched | All 900 |
|---|---|---|---|---|
| Eric's checkpoint (goal anywhere) | 55.7% | 59.0% | 55.0% | 56.6% |
| Same script, `--goal-max 0` (control) | 52.0% | 49.3% | 54.0% | 51.8% |
| Goals within 200 | 72.0% | 69.7% | — | — |
| Goals within 100 (pre-registered on untouched) | 85.0% | 80.7% | **83.0%** | 82.9% |
| Goals within 100, second training seed | 81.7% | 79.0% | 78.0% | 79.6% |
| **Goals within 50** | **89.0%** | **89.0%** | **87.3%** | **88.4%** |
| Goals within 50, re-trained (the saved checkpoint, md5 6b9954fc…) | 89.3% | 88.0% | 88.0% | 88.4% |
| Goals within 25 | 84.7% | 86.7% | — | — |

- Pre-registered test on the untouched episodes: goals-within-100 vs Eric's checkpoint, 83.0% vs 55.0% (96 vs 12).
- **Why it works.** Offline, Eric's waypoint model gives the same prediction error with the true goal and with a random
  wrong goal at every goal distance (e.g. 2.7 vs 2.8 for goals 5–25 steps away). It ignores the goal. The
  goals-within-50 model is strongly goal-sensitive at near distances (1.9 vs 8.6). With far goals, "what happens in the
  next 5 steps" in play data barely depends on the goal, so training on them teaches the model to ignore goals.
- **Test-time goals are not "hundreds of steps away" in practice.** The controller finishes in 70–100 steps, so the
  50-step window matches what it actually faces.
- In closed loop the waypoint goal decides the task: given another task's goal, success drops to about 0%.

## 3. Policies: Eric's GCBC, the latent policy, and combinations

The waypoint model is goals-within-50 throughout. "Full system" = camera-only controller + hand-off + CEM K=10.

### 3a. Main comparison, three CEM seeds (new episodes 200–259, 300 episodes, `--torch-seed 0/1/2`)

| Controller | Seeds 0 / 1 / 2 | Mean ± sd |
|---|---|---|
| Eric's waypoint model + Eric's GCBC | 54.0 / 58.3 / 58.3% | 56.9 ± 2.5 |
| 50-step waypoints + Eric's GCBC | 89.7 / 89.0 / 91.0% | 89.9 ± 1.0 |
| 50-step waypoints + **latent prior where CEM plans** (Eric's GCBC in free space) | 97.7 / 97.0 / 96.7% | **97.1 ± 0.5** |
| Same, no CEM (execute the latent policy's chunk directly) | 96.0 / 95.3 / 95.3% | 95.6 ± 0.4 |

| Comparison | Mean difference, 95% CI over episodes | Pooled pairs (3 × 300) |
|---|---|---|
| 50-step vs Eric's waypoints | +33.0 [29.2, 36.8] | 318 vs 21 |
| Latent prior vs Eric's GCBC prior | +7.2 [5.0, 9.4] | 77 vs 12 |
| CEM vs no CEM (latent prior) | +1.6 [0.2, 2.9] | 22 vs 8 (p = 0.016) |

### 3b. Who drives where: Eric's GCBC only, the latent policy only, and the combination

| Configuration | Success | Episodes |
|---|---|---|
| Eric's GCBC only (seeds CEM near and held; drives in free space) | 88.4–89.9% | 900 / 3×300 |
| **Latent policy only** (CEM prior *and* free-space hand-off) | **5.8%** | test + fresh 600 |
| Latent policy only, no CEM | 4.3% | test + fresh 600 |
| **Combination:** Eric's GCBC in free space + latent prior near and held | **95.8%** (test + fresh), **96.3%** (untouched, pre-registered: 27 vs 2), 96.0% (all 900), 97.1% (new, 3 seeds) | |
| Eric's GCBC chunk executed with no CEM | 15.0% | new 300 |

- **Why the latent policy fails alone.** In free space the flow waypoints barely move: the median latent distance from
  the current state to the waypoint is 5 in free space vs 260 while holding. The inverse-dynamics policy is asked to
  "move almost nothing", so the arm stalls before the cube (61–69 of every 100 episodes never get past the approach).
  Eric's GCBC sees the goal image and reaches the cube.
- **Why the combination wins.** The world-model cost of the starting guess vs the waypoint, medians per decision (new
  episodes):

| Guess from | Phase | Guess cost | Cost of CEM's pick | How far CEM moved (z-scored) |
|---|---|---|---|---|
| Eric's GCBC | near | 6.05 | 0.36 | 1.60 |
| Eric's GCBC | held | **206.8** | 4.09 | 2.60 |
| Latent policy | near | 1.30 | 0.18 | 1.34 |
| Latent policy | held | 4.23 | 0.48 | 1.08 |

  While carrying, the GCBC's guesses are about 50× farther from the waypoint; CEM has to rescue them and sometimes
  fails, which is where the remaining carry failures came from.
- **Ruled out** (new episodes, 300 each):
  - **The gripper.** Latent arm dims + GCBC gripper: 96.7%. GCBC arm + latent gripper: 91.7%. Forcing the gripper fully
    closed while holding: 86.0% with GCBC guesses, 96.7% with latent guesses.
  - **"GCBC proposals just hurt".** CEM with no policy samples: 92.3%.
  - **Training seed.** A second latent policy (`--seed 1`): 97.0%.
- **A final-goal latent policy instead of waypoints** (GC-IDM-style; trained with targets 5–50 steps ahead, aimed at the
  task goal latent; episodes 260–319):
  - everywhere: **0.0%** (same free-space stall);
  - near and held only, with GCBC in free space: 98.0% (vs 96.7% for the waypoint follower, n.s.); without CEM, 95.0%.
  - So what carries contact and carrying is a latent policy trained on near targets plus the phase split. Waypoints
    still feed the free-space detector's input.

### 3c. Improving Eric's image policy instead

`train_policy.py` gets `--goal-max N` and `--goal-mix p` (each sample uses the near window with probability p, otherwise
the whole future). Same IMPALA-small network, 500k steps.

| Image GCBC | Alone (no planning) | Full system | Full system + latent prior where CEM plans |
|---|---|---|---|
| Eric's (goal anywhere) | 15.0% (test + fresh), 20.7% (untouched) | 88.7% (test + fresh), 89.7% (new) | 96.7–97.7% |
| Same script, goal anywhere (control) | 11.7% | 87.3% | — |
| Goals within 50 | **70.3%** (70.1% over 900) | **77.3%** (worse: 36 vs 104 vs Eric's) | — |
| **Mixed** (50% within 50, 50% anywhere) | **74.0%** (260–319), 73.0% (200–259) | 92.0% (260–319), 90.0% (200–259); vs Eric's n.s. | 95.3% (vs 96.7%, n.s.) |

- **Far-goal GCBCs grasp but stall in the carry** (480 of 600 control episodes end mid-carry).
- **The goals-within-50 GCBC carries but grasps worse** (109 of 600 alone-runs end at the grasp). In the full system that
  weakness enters through the hand-off, so it hurts.
- **Mixed goals fix the grasping** (6 of 300 end at the grasp) and give the best image policy alone, but in the full system
  they are no better than Eric's.

**Image policy chasing near goal images** (new episodes 200–259):

| Image GCBC | Expert frame 5 steps ahead (privileged, diagnostic) | Expert frame 25 ahead | Nearest dataset frame to the flow waypoint, alone | Same, full system |
|---|---|---|---|---|
| Eric's | 19.3% | 23.0% | 10.3% | 90.7% |
| Goals within 50 | **89.0%** | **91.0%** | 78.3% | **94.3%** (best image-only) |
| Mixed | — | — | 75.7% | 91.3% |

- Eric's GCBC cannot use even a perfect near goal frame: it learned to ignore its goal.
- A near-goal-trained GCBC given near goals gets about 90% with no world model and no planning.
- Nearest-frame retrieval (a 200k-frame bank) only works where the data covers the scene. It is a diagnostic, not a
  general method.

## 4. Adaptive planning compute (Shaurya's part)

- **Plateau.** With Eric's checkpoint, K=3 is 13–15 points worse than K=10, and K=20/30 add nothing reliable.
- **Free-space hand-off.** +9 to +17 points and 30–40% fewer CEM iterations. The learned free detector matches
  privileged phase.
- **Disagreement gate.** K=10 where the 32 flow samples disagree, else 3: beats random allocation at matched compute
  (test 68 vs 42, fresh 66 vs 36), but spread is mostly a phase proxy and equals a privileged phase gate.
- **Score gate** (new; episodes 260–319). On each decision where CEM would run, one extra predictor call scores the
  starting guess. If its world-model cost is at or below a threshold, the guess is executed; otherwise CEM runs. The
  threshold was fixed from logs on episodes 200–259.

| Starting guesses | Gate | Success | CEM iterations per decision |
|---|---|---|---|
| Eric's GCBC | always CEM | 89.7% | 6.53 |
| Eric's GCBC | **score gate** (plans on 49%) | **92.0%** | **3.02** |
| Eric's GCBC | random gate (plans on 50%) | 71.7% | 3.27 |
| Latent policy | always / never CEM | 96.7% / 97.0% | 6.00 / 0 |
| Latent policy | score gate (plans on 74 / 51 / 24%) | 98.3 / 96.3 / 98.0% | 4.56 / 3.07 / 1.44 |
| Latent policy | random (50%) / phase (held only) | 96.7% / 98.0% | 3.08 / 4.23 |

- With poor guesses, the score gate matches always-planning at half the compute and beats random allocation by 20
  points (74 vs 13 paired). This was exploratory and still needs a confirming run on new episodes.
- With good guesses, allocation does not matter because there is little to fix. The pre-registered test on latent
  guesses: non-inferior, not better than random.

## 5. Novelty: what is known and what looks defensible

Citations were found by two independent literature agents. Each one was opened; the key ones were spot-checked by
reading their arXiv pages.

**Known (cite; do not claim):**
- Subgoal hierarchy over a frozen JEPA world model: **arXiv 2610.26179** ("Learning Goal-Conditioned Subgoals through
  Frozen Hierarchical World Models"; the closest to Eric's original design; Cube 70.4%). Also HWM (2604.03208),
  H-JEPA (2610.06805), HDFlow (2605.04525), HIQL (2307.11949), FF-JEPA (2606.09311), LEAP (1911.08453).
- Latent inverse-dynamics policies replacing CEM on LeWM: GC-IDM (2605.08732; 100–130× cheaper than CEM) and HIJP
  (2610.23615). Both use LeWM's easier 50-step, near-goal Cube protocol.
- Generate subgoals, then an IDM: UniPi (2302.00111), AVDC (2310.08576), Decision Diffuser (2211.15657).
- Near-goal hindsight training makes BC goal-driven: Zhou, Dong, Kao 2026 (2610.09247; nearly the same effect for GCBC,
  on OGBench). SuSIE (2310.10639) trains its low-level GCBC on near goals.
- Real frames as subgoals: SPTM (1803.00653), SoRB (1906.05253).
- Plan only where the policy is weak: "When to Plan" (2607.16421), Fast-TD-MPC (2609.32591), Gao et al. 2026
  (2610.37196; a learned failure readout gating search, the closest precedent for the score gate), AdaReP (2606.23079).
- CEM depth plateaus on LeWM: Zhang et al. 2026 (2610.28011).
- Latent-distance scores are "informative but unreliable" for ranking actions: Zhang & Li (2609.05461). The score gate
  could misfire for this reason.

**Looks defensible (worded carefully):**
1. **The phase split on the official long-horizon tasks.**
   - A latent waypoint or goal follower alone fails (0–6%) because waypoints carry no direction in free space.
   - A goal-image GCBC alone cannot carry.
   - The combination reaches about 97%.
   - This qualifies GC-IDM's ~99% on the easy protocol. The mechanism was not found reported.
2. **A training-free score gate for planning compute.** It matches always-planning at half the compute with poor
   guesses, and beats random by about 20 points. Gao et al. need a learned predictor. Needs confirmation.
3. **Goal-blindness of subgoal generators trained on far goals** (offline true vs wrong goal), the fix (57% → 88–90%), and
   the "match the training window to the distance faced" explanation. Extends Zhou et al. from policies to generators.
4. **Planning's value tracks the quality of the starting guess, measured per decision.** CEM rescues bad guesses
   (15% → 90%) and adds +1.6 [0.2, 2.9] to good ones.
5. **Negative results:**
   - disagreement gating reduces to phase gating;
   - a better component alone (near-goal GCBC, 70%) makes the system worse (77%);
   - nearest-frame goals help only a near-goal-trained GCBC.

## 6. Suggestions for what to look into

1. **Re-check the novelty of claims 1–3** against 2610.26179, GC-IDM, HIJP and Gao et al. (2610.37196) in full text, not
   just abstracts. In particular, check whether any of them run on the official 200-step OGBench tasks.
2. **Confirm the score gate** with Eric's GCBC guesses on new episodes, with a threshold sweep (a success-vs-compute
   curve) and a phase-gate comparison. It is the main adaptive-compute contribution and was exploratory.
3. **Run a second environment** (e.g. OGBench `visual-cube-double` or `visual-scene`) for the key comparisons: goal
   horizon, phase split, planning value vs guess quality. One task family is the biggest weakness for a paper.
4. **Generalize the image-only route.** Nearest-frame goals do not transfer. The general version is a generated near-
   future goal image (SuSIE-style) or a GCBC that takes the latent waypoint as an extra input.
5. **Check the checkpoints and code once shared.** All new models are local:
   - `waypoint_flow_g50.pt` (6b9954fc…);
   - `latent_policy_offset5.pt` (76ac7813…) and `_seed1` (17849c44…);
   - `policy_chunk5_g50.pt` (ec744097…);
   - `policy_chunk5_mix50.pt` (d884229a…);
   - `latent_gcidm_goal5to50.pt` (cb150af9…).

   They should be uploaded to `ericjkge/ogb-cube` along with the code changes.
6. **Caveats to carry into any write-up:**
   - mostly one CEM seed outside section 3a;
   - the 96% variant was designed post hoc and then confirmed on untouched (27 vs 2) and new episodes;
   - compute is counted in CEM iterations, not wall-clock (the flow model's 32 samples × 16 steps per decision is
     uncounted);
   - one environment.
