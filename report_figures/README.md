# Report figures

Paper-sized figures for the final report (vector PDF + 300-dpi PNG, sized for a 7-inch page width; the two
3.4-inch figures fit one column). Every number is computed from `../report_data/` and the per-decision logs, so they
match `FINAL_REPORT_BRIEF.md`. Regenerate with:

```bash
cd own_lewm && python plot_report_figures.py ../report_figures   # needs numpy, matplotlib, imageio, imageio-ffmpeg
```

Colours are a muted slate / sand palette, fixed per controller and checked for separation under protan, deutan and
tritan colour blindness: slate blue `#366380` = score gate, sand `#E4B878` = random gate, terracotta `#B8643F` =
privileged oracle rules, grey `#BDBDBD` = no gate, light blue `#86ACCF` = original (goal-anywhere) waypoints. Bars get a
darker edge of the same hue. Phases (Figs 4a, 5): grey = free space, sage = near the cube, plum = carrying.

## Which controllers and seeds are shown

The main figures (1, 2a, 3, 9) show **five controllers, all with CEM seed 0 on the same 300 episodes**, so every
comparison is paired. Seed 0 is the pre-registered run.

| Controller | Why it is in the main figures |
|---|---|
| Image policy alone | the policy cannot do the task by itself, so planning is needed |
| Plan every step | the naive hierarchy: planning everywhere is expensive and hurts |
| Random gate (p = 0.32, same planning rate as the gate) | the matched-compute control: it is *where* you plan, not how much |
| Oracle*: plan only while carrying (phase read from the simulator) | the obvious hand-written rule; the gate matches it without seeing the phase, with 28% fewer CEM iterations |
| Score gate (ours) | the method |

Shown elsewhere only:
- the "near the cube or carrying" oracle: as one point in Fig 2a (more planning, lower success) and in Fig 10;
- the second CEM seed: in Fig 10 and one sentence ("a second CEM seed gives 89.7% for the gate and 39.0% for random");
- the original-waypoint controllers: in Fig 7 (the 2×2).

Common practice is one number per method in the main figures (a fixed seed, or the mean over seeds with its spread),
with other seeds in the text or appendix.

## Suggested figure plan

| # | File | Where in the report | Suggested caption |
|---|---|---|---|
| 1 | `video_assets/method_diagram/score_gate_method.svg` (existing) | Method | One decision of the controller. The waypoint model proposes a latent 5 steps ahead and the image policy proposes a 5-action chunk. One world-model call scores the chunk against the waypoint; CEM refines it only if the cost exceeds τ = 66.1. |
| 2 | `video_assets/primer_media/tasks_start_goal.png` (existing) | Task setup | The five evaluation tasks: start and goal images as the robot sees them (64 × 64). |
| 3 | `fig01_main_results` | Main result | Success on 300 paired episodes per controller (episodes 380–439, pre-registered, same seeds for every controller). The score gate matches an oracle that reads the phase from the simulator and plans only while carrying (90.3% vs 91.3%, n.s.) with 28% fewer CEM iterations, and beats a random gate that plans on the same share of decisions by 47 points (a second CEM seed: 89.7% vs 39.0%). |
| 4 | `fig02_success_vs_compute` | Main result / compute | (a) Success vs CEM iterations. Planning more is not better: planning every step and the near-or-carrying oracle use the most compute and do worse. (b) Score gate vs random gate at three matched budgets (pre-registered batch W): the gate is ahead at every budget, most at low budgets. |
| 5 | `fig04_why_the_gate_works` | Analysis | (a) The guess cost of the policy's chunk, by phase (6,347 decisions): low in free space and near the cube, high while carrying. (b) As a result the gate plans almost only while carrying, like the oracle, while the random gate plans everywhere. Phases are labelled from the simulator for analysis only; the gate never sees them. |
| 6 | `fig05_episode_timeline` | Analysis / qualitative | One episode under the score gate. Frame borders and bars are coloured by phase; hatched bars are decisions where CEM ran. |
| 7 | `fig03_failure_stages` | Analysis | Furthest stage each episode reached. Planning every step mostly fails before the grasp; the policy alone and the random gate mostly fail mid-carry; the gate's few failures are late. |
| 8 | `fig08_goal_horizon` | Waypoints | Training the waypoint model on goals within N steps (always-plan controller; n = 600–900 per point). |
| 9 | `fig07_waypoints_x_gate` | Waypoints / ablation | Waypoint model × gate. The near-goal waypoints only pay off once the gate stops planning in free space and near the cube. |
| 10 | `fig06_qualitative_comparison` | Qualitative (optional) | The same episode under three controllers. Planning every step never grasps the cube; the random gate grasps it but loses it mid-carry; the score gate places it at step 71. |
| 11 | `fig10_paired_effects` | Statistics (main text or appendix) | Paired differences with 95% bootstrap CIs and exact McNemar tests. Grey band: ±3 points. |
| 12 | `fig11_build_ladder` | Appendix or intro | How the system was built, one change per bar. |
| 13 | `fig09_per_task` | Appendix | Success per task (60 episodes per cell). Tasks 4 and 5 are the hardest for every controller. |

For a short paper, the core set is figures 1, 3, 4 and 5 (method, main result, compute, why it works) plus 8 or 9
(waypoints). Everything else can go to an appendix.

## Notes

- Figure 4 uses the second-seed runs (`z2gate_s1`, `z2rand_s1`): they are the only 300-episode gate runs whose
  per-decision logs (the guess cost at every decision) are in the repo. Say so in its caption. Its carrying median is
  209.7; the brief's 218 is from batch Y. Both are well above τ.
- Figures 5 and 10 use renders of episode 1385 from `video_assets/` (the same episode as the video montage). Frame i
  is simulator step i.
- `fig02` (b) and `fig11`'s last bar use earlier controller versions (section 3.5 of the brief); the captions above
  and the brief say so.
