# Side results: the latent policy (set aside; not part of the main report)

This file keeps the latent-policy work out of the main story. The final report is based on
[`FINAL_REPORT_BRIEF.md`](../FINAL_REPORT_BRIEF.md) (image policy + learned waypoints + score gate).

**Why it is set aside (decision, 2026-11-30):**
- It complicates the narrative "policies are fast but unreliable, planning is reliable but expensive". With latent
  guesses, planning adds only about 1.6 points.
- Latent inverse-dynamics policies on LeWM already exist (GC-IDM, HIJP), so it is the least novel piece.

Use this file only to answer "why not a latent policy?" or for an appendix.

## What it is

- **Model:** a 3×512 MLP (0.83M params). Input [z_t, z_target, z_target − z_t], all standardised LeWM latents (192-d
  each). Output: a 5-action chunk, clamped to [−1, 1].
- **Training:** inverse dynamics in LeWM latent space.
  - Every play frame t of `visual-cube-single-play-v0` is a training example with target z_{t+5}; the label is the 5
    actions actually taken.
  - 100k steps, batch 1024, AdamW with cosine decay, about 4 minutes on a 4090.
  - Script `own_lewm/train_latent_policy.py`; checkpoint `side_latent_policy/checkpoints/latent_policy_offset5.pt` (md5 76ac7813…).
    Second seed `latent_policy_offset5_seed1.pt` (17849c44…).
- **Use:** at each replan it is aimed at the current flow waypoint (5 steps ahead), and its chunk replaces the image
  policy's chunk as the CEM seed. "latplan" = it seeds CEM only where CEM runs (near the cube and while holding). The
  image policy still drives in free space.

## Results (single cube, same protocol as the brief)

### Main comparison, three CEM seeds (episodes 200–259, 300 episodes each)

| Controller | Seeds 0 / 1 / 2 | Mean ± sd |
|---|---|---|
| 50-step waypoints + image policy (the brief's main controller) | 89.7 / 89.0 / 91.0% | 89.9 ± 1.0 |
| 50-step waypoints + **latent policy where CEM plans** | 97.7 / 97.0 / 96.7% | **97.1 ± 0.5** |
| Same, no CEM (execute the latent chunk directly) | 96.0 / 95.3 / 95.3% | 95.6 ± 0.4 |

- Latent vs image guesses: +7.2 [5.0, 9.4] (77 vs 12 pooled over seeds).
- CEM vs no CEM with latent guesses: +1.6 [0.2, 2.9] (22 vs 8, p = 0.016).
- latplan over all 1,800 episodes: 96.4%. Pre-registered on untouched episodes: 96.3% (27 vs 2 vs the image-policy
  controller).

### Who drives where

| Configuration | Success |
|---|---|
| Latent policy everywhere (also in free space), with CEM | 5.8% (600) |
| Latent policy everywhere, no CEM | 4.3% (600) |
| Image policy in free space + latent policy near and held | 95.8–97.1% |

- **Why it fails alone.** In free space the waypoints barely move: the median latent distance to the waypoint is 5 in
  free space vs 260 while holding. The inverse-dynamics policy is asked to move almost nothing, so the arm stalls
  before the cube (61–69 of every 100 episodes never get past the approach). The image policy sees the goal image and
  reaches the cube.
- **Why the combination wins** (median world-model cost of the guess vs the waypoint, per decision):

  | Guess from | Near the cube | Holding the cube |
  |---|---|---|
  | Image policy | 6.05 | 206.8 |
  | Latent policy | 1.30 | 4.23 |

### Ruled out (300 episodes each)

- **The gripper:**
  - latent arm + image gripper: 96.7%;
  - image arm + latent gripper: 91.7%;
  - forcing the gripper fully closed while holding: 86.0% with image guesses, 96.7% with latent guesses.
- **"Image proposals just hurt":** CEM with no policy samples scores 92.3%.
- **Training seed:** a second latent policy scores 97.0%.
- **A final-goal latent policy** (GC-IDM-style; targets 5–50 steps ahead, aimed at the task goal latent; episodes
  260–319):
  - everywhere: 0.0%;
  - near and held only: 98.0% (n.s. vs 96.7%); without CEM, 95.0%.

### Score gate with latent guesses (episodes 260–319)

| Gate | Success | CEM iterations per decision |
|---|---|---|
| Always / never CEM | 96.7% / 97.0% | 6.00 / 0 |
| Score gate, thresholds 1.27 / 3.12 / 7.57 (plans on 74 / 51 / 24%) | 98.3 / 96.3 / 98.0% | 4.56 / 3.07 / 1.44 |
| Random (50%) / phase (held only) | 96.7% / 98.0% | 3.08 / 4.23 |

With good guesses there is little for planning to fix, so how compute is allocated does not matter. The pre-registered
H1 was only partly met: the gate was non-inferior to always-CEM, but did not beat random (96.3% vs 96.7%). This supports the brief's section 5.6: planning's value tracks guess
quality.

## Related work for this piece

- GC-IDM (arXiv 2605.08732): goal-conditioned inverse dynamics on LeWM, 100–130× cheaper than CEM.
- HIJP (2610.23615).
- Generate subgoals, then an IDM: UniPi (2302.00111), AVDC (2310.08576), Decision Diffuser (2211.15657).

GC-IDM and HIJP use LeWM's easier 50-step near-goal Cube protocol. The phase-split observation (a latent follower fails
in free space on the official 200-step tasks) was not found reported, but it is a modest point.

## Files

- Configurations in `own_lewm/results/compute_cuda/compact_cuda.json`:
  - `flowg50latplanpixfree10m32` (and `…S1`, `…S2`): latplan;
  - `flowg50latplannocempixfree10m32*`: latplan without CEM;
  - `flowg50latpixfree10m32`, `flowg50latnoplan`: the latent policy everywhere;
  - `latgate*`: gates on latent guesses;
  - `gcidm*`: final-goal latent policies;
  - `flowg50latarm…`, `flowg50latgrip…`: the gripper splits.
- Long form: `own_lewm/results/compute/README.md`, Updates 6–8.
