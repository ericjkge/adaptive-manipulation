# Latent policy: side results, NOT part of the final report

Everything here is set aside. The final report and video are about the image policy + learned waypoints + score gate,
described in [`../FINAL_REPORT_BRIEF.md`](../FINAL_REPORT_BRIEF.md). Use this folder only to answer "why not a latent
policy?" or for an appendix.

| What | Where |
|---|---|
| Results, and why they are set aside | [`SIDE_RESULTS_latent_policy.md`](SIDE_RESULTS_latent_policy.md) |
| Checkpoints | `checkpoints/`: `latent_policy_offset5.pt` (md5 76ac7813…), `latent_policy_offset5_seed1.pt` (17849c44…), `latent_gcidm_goal5to50.pt` (cb150af9…), `latent_gcidm_goalanywhere.pt` (9480d282…) |
| Training code | `own_lewm/train_latent_policy.py` (kept there because the image-policy runs also use it, with `--steps 1`, to cache LeWM latents for the nearest-frame bank) |
| Controller flags | `own_lewm/closed_loop_budget.py`: `--latent-policy`, `--latent-policy-where`, `--latent-policy-goal` and related options. All are off by default; the final method never uses them. |
| Per-episode results | `own_lewm/results/compute_cuda/compact_cuda.json`, configurations whose names contain `lat` or `gcidm` (for example `flowg50latplanpixfree10m32`, `latgate*`, `gcidm*`) |
