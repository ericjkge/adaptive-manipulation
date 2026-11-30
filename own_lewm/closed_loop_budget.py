"""Closed-loop planning compute: fixed CEM budgets vs adaptive (per-replan) budgets in the 1-block hierarchy.

Controller = the 23% benchmark setting of eval_hierarchical.py (--controller cem_mix --horizon 1 --lookahead 5
--execute best, oracle waypoints from the scripted expert's path, replan every block, 200-step budget, env success),
reimplemented here with a per-replan iteration budget. Official tasks, seeds task*1000+ep (as eval_hierarchical.py).

Budget rules (--rule):
  fixed  : K = --iters at every replan (K = 0 executes the GCBC chunk alone: the policy-only baseline)
  phase  : privileged oracle schedule. Phase from the true sim state at the replan:
             held   = cube lifted more than --lift above its rest height
             near   = cube resting and end-effector within --near-dist of it (grasping / releasing)
             free   = otherwise (approach / retreat)
           K = --phase-iters HELD NEAR FREE (an upper bound for any gate that can only see the phase)
  stall  : anytime CEM with a stopping rule on LeWM's own predicted cost: run until the mean ELITE predicted cost (the
           CEM distribution's convergence; the per-iteration argmin is too noisy because 2/3 of the samples are redrawn
           around the policy every iteration) has not improved by more than --stall-tol (relative) over
           --stall-patience iterations; min --min-iters, max --iters. Use with --execute sofar.
  thresh : cheap-signal gate: run 1 iteration; if its mean elite predicted cost is above --thresh, continue to --iters
  dist   : decision-time gate on the latent distance to the waypoint d = ||z0 - z_wp||^2 (no extra rollouts):
           K = --dist-iters[i] for the first bin i with d < --dist-bins[i] (last entry of --dist-iters otherwise)
  random : K = --iters with probability --p-high, else --k-low (matched-compute random-allocation control)
  lost   : K = --iters, except K = 0 (policy alone) when the robot is "lost": privileged phase free (cube not lifted, EE
           > --near-dist from the cube) AND d_wp > --lost-dist. Oracle waypoints only move forward along the expert path,
           so once the expert is past the grasp and the robot is not, the waypoint asks for a carried cube that is on the
           table: planning toward it cannot help. Threshold chosen from fixed10 logs (blocks 0/40); validate on ep60-79.
--policy-gripper [always|held]: CEM searches only arm motion; the gripper command (action dim 4) of every sample is the
           policy chunk's (always, or only while the cube is lifted).
--waypoints: oracle (scripted expert path, privileged) or flow (Eric's learned latent waypoint model, train_waypoint_flow.py,
           conditioned on the latents of the last 3 replans and the goal latent; --flow-samples > 1 averages several samples).
           With flow, the oracle waypoint is still computed for diagnostics only (logged as d_or = ||z_flow - z_oracle||^2).
--flow-select (with --flow-samples N > 1): mean (average the N samples), medoid (the sample with the smallest total
           squared distance to the others: always a real sample), or reach (the sample nearest to LeWM's prediction of the
           policy chunk's outcome: the most reachable one). --flow-topk k > 1 averages the k samples nearest that anchor
           instead (keeps most of the averaging's noise reduction while moving toward one mode). Logged per replan:
           spread = mean squared distance of the N samples to their mean (the flow model's disagreement about the next
           waypoint); mm = ||medoid - mean||^2 and eig1 = top eigenvalue share of the sample covariance (multimodality).
  spread : adaptive-compute gate on that disagreement: K = --iters if spread > --spread-thresh, else --k-low
           (--spread-invert: K = --iters if spread <= --spread-thresh, else --k-low)
           (threshold set on calibration episodes; compare with --rule random at the same mean K).
--held-from: how --policy-gripper held decides "held": sim (cube height, privileged), contact (the gripper pad's
           contact-force proprio, a sensor a real gripper has) or learned (logistic classifier on the latent and log d_wp,
           --held-clf, trained with train_lost_clf.py --label held; pixels only).
  lost_learned : like lost, but "lost" is predicted by a logistic classifier on the latent and log d_wp (no sim state).
--no-refit: best-of-N control; the CEM distribution is never refit (pair with --execute sofar).
--execute: final (lowest predicted cost in the last iteration run; the benchmark) or sofar (lowest over all iterations).
Logged per replan: iterations used, rollouts, wall time, privileged phase, predicted costs; per episode: success, steps,
furthest phase reached (failure_phases.py definitions). Same seeds for every rule, so comparisons are paired.
"""
import os, sys, json, time, argparse
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import torch

sys.path.insert(0, os.environ.get('LEWM_REPO', '/workspace/le-wm'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco  # noqa: E402
import ogbench  # noqa: E402
from ogbench.manipspace import lie  # noqa: E402
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle  # noqa: E402
from common import to_model_pixels  # noqa: E402
from train_policy import GCBCPolicy  # noqa: E402
from train_waypoint_flow import WaypointFlow  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--env', default='visual-cube-single-v0')
ap.add_argument('--lewm', required=True)
ap.add_argument('--gcbc', required=True)
ap.add_argument('--latent-policy', default=None, help='train_latent_policy.py checkpoint: the policy chunk (CEM prior and '
                'hand-off; see --latent-policy-where) comes from this latent policy aimed at the first waypoint instead of the '
                'image GCBC policy')
ap.add_argument('--cem-gate', choices=['none', 'cost', 'random', 'held'], default='none', help='on replans where CEM would run: '
                'cost = plan only if the world-model cost of the (clamped) prior chunk vs the waypoint exceeds --cem-gate-thresh, '
                'else execute the prior; random = plan with probability --cem-gate-p; held = plan only while the held signal fires')
ap.add_argument('--cem-gate-thresh', type=float, default=3.0)
ap.add_argument('--cem-gate-p', type=float, default=0.5)
ap.add_argument('--latent-policy-goal', choices=['waypoint', 'final'], default='waypoint', help='target latent for the latent '
                "policy: the first flow/oracle waypoint, or the task's goal-image latent (a goal-conditioned latent IDM)")
ap.add_argument('--no-expert', action='store_true', help='skip the scripted-expert rollout (diagnostics / oracle waypoints only; '
                'required for multi-cube envs, where the plan oracle is single-target); needs --waypoints flow')
ap.add_argument('--no-cem', action='store_true', help='where CEM would run (kmax > 0), execute the prior chunk directly instead '
                '(diagnostic: how much does the search add over its starting guess?)')
ap.add_argument('--latent-policy-dims', choices=['all', 'arm', 'gripper'], default='all', help='which action dims of the '
                'chunk come from the latent policy (the rest from the GCBC); the gripper (dim 4) is what --policy-gripper held pins')
ap.add_argument('--latent-policy-where', choices=['all', 'plan'], default='all', help="'plan': use the latent policy only "
                'on replans where CEM runs (kmax > 0); hand-off replans keep the image GCBC chunk')
ap.add_argument('--episodes', type=int, default=20, help='per task')
ap.add_argument('--first-ep', type=int, default=0)
ap.add_argument('--rule', choices=['fixed', 'phase', 'stall', 'thresh', 'dist', 'random', 'lost', 'lost_learned', 'spread'],
                default='fixed')
ap.add_argument('--dist-bins', type=float, nargs='*', default=[])
ap.add_argument('--dist-iters', type=int, nargs='*', default=[30])
ap.add_argument('--lost-dist', type=float, default=100.0)
ap.add_argument('--p-high', type=float, default=0.25)
ap.add_argument('--k-low', type=int, default=1)
ap.add_argument('--no-refit', action='store_true')
ap.add_argument('--policy-gripper', nargs='?', const='always', default='never', choices=['never', 'always', 'held'],
                help='take the gripper command from the policy chunk: never, always, or only while the cube is lifted')
ap.add_argument('--seed-per-episode', action='store_true',
                help='re-seed torch and the allocation RNG at every episode from its env seed (tighter pairing across rules)')
ap.add_argument('--save-latents', default=None, help='npz path: per-replan latent z0, d_wp, c1, phase, episode id')
ap.add_argument('--lost-clf', default=None, help='rule lost_learned: path to a .pt logistic classifier on [z0, log d_wp]')
ap.add_argument('--lost-p', type=float, default=0.5, help='rule lost_learned: probability threshold')
ap.add_argument('--torch-seed', type=int, default=None, help='CEM sampling seed (default: --seed); env seeds unchanged')
ap.add_argument('--iters', type=int, default=30, help='fixed: K; stall/thresh: max')
ap.add_argument('--phase-iters', type=int, nargs=3, default=[30, 30, 3], metavar=('HELD', 'NEAR', 'FREE'))
ap.add_argument('--stall-tol', type=float, default=0.01)
ap.add_argument('--stall-patience', type=int, default=2)
ap.add_argument('--min-iters', type=int, default=1)
ap.add_argument('--thresh', type=float, default=1.0)
ap.add_argument('--samples', type=int, default=300)
ap.add_argument('--policy-frac', type=float, default=2 / 3)
ap.add_argument('--policy-std', type=float, default=0.3)
ap.add_argument('--execute', choices=['final', 'sofar'], default='final')
ap.add_argument('--lookahead', type=int, default=5)
ap.add_argument('--search', type=int, default=20)
ap.add_argument('--lift', type=float, default=0.01)
ap.add_argument('--near', type=float, default=0.04, help='failure-phase: xy distance that counts as over the target')
ap.add_argument('--near-dist', type=float, default=0.05, help='phase rule: end-effector-to-cube distance for "near"')
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
ap.add_argument('--recover-waypoints', action='store_true',
                help='oracle recovery: when the robot is lost (privileged test, --lost-dist), re-run the scripted expert from '
                     'the current sim state and track that fresh path (upper bound for state-conditioned waypoints)')
ap.add_argument('--recover-min-gap', type=int, default=3, help='min replans between two waypoint re-plans')
ap.add_argument('--save-frames', default=None, help='dir: save each episode\'s 64px observations, a 192px render, '
                'the per-step phase and the replan log (npz), for videos')
ap.add_argument('--frame-size', type=int, default=192, help='--save-frames: side of the front-camera render, px')
ap.add_argument('--held-from', choices=['sim', 'contact', 'learned'], default='sim')
ap.add_argument('--held-clf', default=None, help='--held-from learned: .pt logistic classifier on [z0, log d_wp]')
ap.add_argument('--held-p', type=float, default=0.5)
ap.add_argument('--waypoints', choices=['oracle', 'flow'], default='oracle')
ap.add_argument('--flow', default=None, help='waypoint flow checkpoint (--waypoints flow)')
ap.add_argument('--flow-index', type=int, default=0, help='flow waypoint targeted (0: 5 env steps ahead); horizon is 1 block')
ap.add_argument('--horizon', type=int, default=1, help='CEM horizon in blocks; block h is scored against the waypoint '
                '5*(h+1) steps ahead (flow index h, or the oracle path); only the first block is executed')
ap.add_argument('--flow-goal', choices=['true', 'other'], default='true', help='goal ablation: other = the goal image of '
                'the next task (same seed) fed to the waypoint model only')
ap.add_argument('--policy-goal', choices=['true', 'other', 'expert', 'nn'], default='true', help="goal image given to the GCBC: "
                "true = the task's goal image; other = another task's (ablation); expert = the scripted expert's frame "
                "--policy-goal-k steps past the current progress point (privileged diagnostic); nn = the dataset frame whose "
                "latent is nearest the first flow waypoint (--nn-bank)")
ap.add_argument('--policy-goal-k', type=int, default=5)
ap.add_argument('--nn-bank', default=None, help='prefix of <prefix>_obs.npy (N,64,64,3 uint8) and <prefix>_z.npy (N,D) for --policy-goal nn')
ap.add_argument('--gcbc-near', default=None, help='a second image GCBC used only on replans where CEM runs (kmax > 0): its chunk '
                'becomes the CEM prior; hand-off replans keep --gcbc with the task goal')
ap.add_argument('--gcbc-near-goal', choices=['true', 'nn'], default='nn', help="goal image for --gcbc-near: the task's goal, or the "
                'dataset frame nearest the first flow waypoint (--nn-bank)')
ap.add_argument('--held-grip-close', action='store_true', help='while the held signal fires, pin the gripper to the full-close '
                'command (+1) instead of copying the prior chunk')
ap.add_argument('--wm-history', type=int, default=1, help='LeWM context: the real latents of the last N replans and the '
                'action blocks executed between them (1 = current latent only, as eval_hierarchical)')
ap.add_argument('--flow-steps', type=int, default=16)
ap.add_argument('--flow-samples', type=int, default=1, help='number of flow samples per replan (see --flow-select)')
ap.add_argument('--flow-select', choices=['mean', 'medoid', 'reach'], default='mean')
ap.add_argument('--spread-thresh', type=float, default=None, help='rule spread: flow-sample spread above which K = --iters')
ap.add_argument('--spread-invert', action='store_true', help='rule spread: high K when spread is LOW (direction control)')
ap.add_argument('--flow-topk', type=int, default=1, help='medoid/reach: average the k samples nearest the anchor')
ap.add_argument('--deterministic', action='store_true', help='CUDA: deterministic kernels (for exact re-runs)')
a = ap.parse_args()
dev = a.device
if a.deterministic:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
torch.manual_seed(a.seed if a.torch_seed is None else a.torch_seed)
rng_alloc = np.random.default_rng(1000 + (a.seed if a.torch_seed is None else a.torch_seed))
CLF = None
assert a.rule != 'spread' or (a.spread_thresh is not None and a.waypoints == 'flow' and a.flow_samples > 1)
if a.rule == 'lost_learned':
    CLF = {k: v.float().to(dev) for k, v in torch.load(a.lost_clf, map_location='cpu').items()}
HCLF = None
if a.policy_gripper == 'held' and a.held_from == 'learned':
    HCLF = {k: v.float().to(dev) for k, v in torch.load(a.held_clf, map_location='cpu').items()}
LAT = []


def clf_p(C, z0, d_wp):  # classifiers trained with train_lost_clf.py --zonly use the latent alone
    x = z0[0].float() if C['w'].shape[0] == z0.shape[-1] else \
        torch.cat([z0[0].float(), torch.tensor([np.log1p(d_wp)], device=z0.device, dtype=torch.float32)])
    return float(torch.sigmoid(((x - C['mu']) / C['sd']) @ C['w'] + C['b']))

env = ogbench.make_env_and_datasets(a.env.replace('-v0', '-play-v0'), env_only=True)
U = env.unwrapped
NCUBE = getattr(U, '_num_cubes', 1)
assert NCUBE == 1 or a.no_expert, 'multi-cube envs need --no-expert (the scripted plan oracle here is single-target)'
assert not a.no_expert or a.waypoints == 'flow', '--no-expert needs learned (flow) waypoints'
ck = torch.load(a.lewm, map_location='cpu', weights_only=False)
wm = ck['model'].to(dev).eval()
amean, astd = ck['action_mean'].to(dev), ck['action_std'].to(dev)
FS = ck['frameskip']; A = len(amean); BD = FS * A
ZLO = ((-1 - amean) / astd).repeat(FS); ZHI = ((1 - amean) / astd).repeat(FS)
g = torch.load(a.gcbc, map_location='cpu', weights_only=False)
assert g['chunk'] == FS
pol = GCBCPolicy(g['action_dim'], g['chunk']).to(dev).eval(); pol.load_state_dict(g['state_dict'])
NN_OBS = NN_Z = None
if a.policy_goal == 'nn' or (a.gcbc_near and a.gcbc_near_goal == 'nn'):
    assert a.nn_bank and a.waypoints == 'flow', 'nearest-frame goals need --nn-bank and flow waypoints'
    NN_OBS = np.load(a.nn_bank + '_obs.npy', mmap_mode='r')
    NN_Z = torch.from_numpy(np.load(a.nn_bank + '_z.npy')).float().to(dev)
PN = None
if a.gcbc_near:
    gn = torch.load(a.gcbc_near, map_location='cpu', weights_only=False)
    PN = GCBCPolicy(gn['action_dim'], gn['chunk']).to(dev).eval(); PN.load_state_dict(gn['state_dict'])
LP = None
if a.latent_policy:
    from train_latent_policy import LatentPolicy
    lc = torch.load(a.latent_policy, map_location='cpu', weights_only=False)
    LP = LatentPolicy(**lc['cfg']).to(dev).eval(); LP.load_state_dict(lc['state_dict'])
    assert lc['offset'] == FS and lc['cfg']['chunk'] == FS, 'the latent policy must target the waypoint one block ahead'
    assert not (a.rule == 'fixed' and a.iters == 0), 'the latent policy needs waypoints (use --rule phase --phase-iters 0 0 0)'
flow = None
if a.waypoints == 'flow':
    fc = torch.load(a.flow, map_location='cpu', weights_only=False)
    flow = WaypointFlow(**fc['cfg']).to(dev).eval(); flow.load_state_dict(fc['state_dict'])
    assert a.flow_index == 0 and a.lookahead == FS, 'CEM block h must target the waypoint h+1 blocks ahead'
    assert a.horizon <= fc['cfg']['waypoints'], 'the flow model gives one waypoint per planned block'
    assert fc.get('frameskip', FS) == FS, 'flow waypoints must be spaced one LeWM block apart'
assert a.lookahead == FS and 1 <= a.wm_history <= ck['history'] and a.horizon >= 1
H = a.horizon; WMH = a.wm_history
S = a.samples; N_POL = int(round(a.policy_frac * S)); TOPK = max(2, S // 10)


def key(info, suffix, n=None):
    ks = [k for k in info if k.endswith(suffix)]
    v = np.asarray(info[ks[0]], dtype=np.float64).reshape(-1)
    return v[:n] if n else v


cube = lambda info: key(info, 'block_0_pos', 3)
# NCUBE (set right after the env is made): every phase / diagnostic below uses all cubes (identical to block 0 when there is one)
cubes_all = lambda info: np.stack([key(info, f'block_{i}_pos', 3) for i in range(NCUBE)])
ee = lambda info: key(info, 'effector_pos', 3)
contact = lambda info: float(key(info, 'gripper_contact')[0]) > 0.5


@torch.no_grad()
def encode(frames):
    x = torch.from_numpy(np.ascontiguousarray(np.stack(frames))).to(dev)
    return torch.cat([wm.encode({'pixels': to_model_pixels(x[i:i + 256][:, None])})['emb'][:, 0]
                      for i in range(0, len(x), 256)])


to_env = lambda zb: (zb.view(FS, A) * astd + amean).clamp(-1, 1).cpu().numpy()


@torch.no_grad()
def rollout(ctx_z, ctx_a, cand):
    """ctx_z (L, D): real latents of the last L replans, current last; ctx_a (L-1, BD): z-scored blocks executed between
    them; cand (S, H, BD). Returns predicted latents after each planned block, (S, H, D). As in LeWM training, the action
    at position i is the block applied after frame i; at most WMH frames of context (the trained history is 3)."""
    n = cand.shape[0]
    emb = ctx_z[None].expand(n, -1, -1)
    ae = wm.action_encoder(torch.cat([ctx_a[None].expand(n, -1, -1), cand], 1))  # per-position (kernel-1) encoder
    out = []
    for h in range(cand.shape[1]):
        L = emb.shape[1]; lo = max(0, L - WMH)
        nxt = wm.predict(emb[:, lo:], ae[:, lo:L])[:, -1:]
        emb = torch.cat([emb, nxt], 1); out.append(nxt[:, 0])
    return torch.stack(out, 1)


@torch.no_grad()
def plan(ctx_z, ctx_a, zts, prior, kmax, stop, pin_grip=False):
    """CEM + policy proposals over H blocks (H = 1: exactly eval_hierarchical.plan). zts (H, D): waypoint for each block.
    Policy proposals set the first block only (the policy sees the current frame); later blocks start from N(0, 1) in
    z-scored action space, as eval_hierarchical does. Cost = sum over blocks of the squared latent distance. stop(k, hist)
    -> bool decides after iteration k (1-based) whether to stop early, given the mean elite cost per iteration so far."""
    mean = torch.zeros(H, BD, device=dev); std = torch.ones_like(mean)
    best_c, best_x, hist, ehist = float('inf'), None, [], []
    for k in range(1, kmax + 1):
        cand = mean + std * torch.randn(S, H, BD, device=dev); cand[0] = mean
        cand[:N_POL, 0] = prior + a.policy_std * torch.randn(N_POL, BD, device=dev); cand[0, 0] = prior
        cand = torch.maximum(torch.minimum(cand, ZHI), ZLO)
        if pin_grip:
            cand.view(S, H, FS, A)[:, :, :, 4] = prior.view(FS, A)[None, :, 4]
        cost = (rollout(ctx_z, ctx_a, cand) - zts[None]).pow(2).sum(-1).sum(-1)
        if k == 1:
            plan.c_prior = float(cost[0])  # cand[0] is the (clamped) prior when H == 1
        i = int(cost.argmin()); c = float(cost[i])
        fin_x, fin_c = cand[i], c
        if c < best_c:
            best_c, best_x = c, cand[i].clone()
        hist.append(best_c)
        eidx = cost.topk(TOPK, largest=False).indices
        ehist.append(float(cost[eidx].mean()))
        elite = cand[eidx]
        if not a.no_refit:
            mean, std = elite.mean(0), elite.std(0)
        if stop(k, ehist):
            break
    x, c = (fin_x, fin_c) if a.execute == 'final' else (best_x, best_c)
    return to_env(x[0]), k, c, hist


def stop_rule(phase, d_wp, z0=None, spread=None):
    if a.rule == 'spread':
        high = spread is not None and ((spread <= a.spread_thresh) if a.spread_invert else (spread > a.spread_thresh))
        return (a.iters if high else a.k_low), lambda k, h: False
    if a.rule == 'dist':
        K = next((k for b, k in zip(a.dist_bins, a.dist_iters) if d_wp < b), a.dist_iters[-1])
        return K, lambda k, h: False
    if a.rule == 'random':
        return (a.iters if rng_alloc.random() < a.p_high else a.k_low), lambda k, h: False
    if a.rule == 'fixed':
        return a.iters, lambda k, h: False
    if a.rule == 'lost_learned':
        p_lost = clf_p(CLF, z0, d_wp)
        return (0 if p_lost > a.lost_p else a.iters), lambda k, h: False
    if a.rule == 'lost':
        return (0 if phase == 'free' and d_wp > a.lost_dist else a.iters), lambda k, h: False
    if a.rule == 'phase':
        return dict(held=a.phase_iters[0], near=a.phase_iters[1], free=a.phase_iters[2])[phase], lambda k, h: False
    if a.rule == 'stall':
        def f(k, h):
            if k < max(a.min_iters, a.stall_patience + 1):
                return False
            ref = h[-1 - a.stall_patience]
            return (ref - h[-1]) <= a.stall_tol * max(ref, 1e-8)
        return a.iters, f
    if a.rule == 'thresh':
        return a.iters, lambda k, h: k == 1 and h[0] <= a.thresh


def priv_phase(info, z_rest):
    c, e = cubes_all(info), ee(info)  # (N, 3); z_rest (N,)
    if (c[:, 2] > z_rest + a.lift).any():
        return 'held'
    return 'near' if np.linalg.norm(e[None] - c, axis=1).min() <= a.near_dist else 'free'


def furthest_phase(cubes, contacts, target, z_rest, success):  # failure_phases.py definitions
    if success:
        return 'success'
    if not any(contacts):
        return 'approach'
    upc = cubes[:, :, 2] > z_rest[None] + a.lift  # (T, N)
    up = upc.any(1)
    if not up.any():
        return 'grasp'
    run, best = 0, 0
    for u in up:
        run = run + 1 if u else 0
        best = max(best, run)
    if best < FS:
        return 'lift'
    if not (upc & (np.linalg.norm(cubes[:, :, :2] - target[None, :, :2], axis=2) <= a.near)).any():
        return 'carry'
    return 'place'


def reset(task, seed):
    np.random.seed(seed)
    return env.reset(options=dict(task_id=task, render_goal=False), seed=seed)


def expert(ob, info):  # as eval_hierarchical.expert_rollout
    oracle = CubePlanOracle(env=env, noise=0.0)
    mid = U._cube_target_mocap_ids[0]
    oi = dict(info)
    oi['privileged/target_block'] = 0
    oi['privileged/target_block_pos'] = U._data.mocap_pos[mid].copy()
    oi['privileged/target_block_yaw'] = np.array([lie.SO3(wxyz=U._data.mocap_quat[mid]).compute_yaw_radians()])
    oracle.reset(ob, oi)
    frames, cur = [ob], oi
    for _ in range(200):
        ob, _, term, trunc, cur = env.step(oracle.select_action(ob, cur))
        frames.append(ob)
        if oracle.done or term or trunc:
            break
    return frames


def expert_from_here(ob, info, max_steps):
    """Scripted expert from the CURRENT sim state (unwrapped steps, so the time limit is untouched); the full MjData and
    the env's success flag are restored afterwards, so the real episode continues exactly where it was."""
    snap = mujoco.MjData(U._model); mujoco.mj_copyData(snap, U._model, U._data); succ0 = U._success
    oracle = CubePlanOracle(env=env, noise=0.0)
    mid = U._cube_target_mocap_ids[0]
    oi = dict(info)
    oi['privileged/target_block'] = 0
    oi['privileged/target_block_pos'] = U._data.mocap_pos[mid].copy()
    oi['privileged/target_block_yaw'] = np.array([lie.SO3(wxyz=U._data.mocap_quat[mid]).compute_yaw_radians()])
    oracle.reset(ob, oi)
    frames, cur, o = [ob], oi, ob
    for _ in range(max(max_steps, 1)):
        o, _, term, _, cur = U.step(oracle.select_action(o, cur))
        frames.append(o)
        if oracle.done or term:
            break
    mujoco.mj_copyData(U._data, U._model, snap); U._success = succ0  # no mj_forward: it would move site_xpos (see compute_hops)
    return frames


_hr = None


def hires():
    global _hr
    if _hr is None:
        side = max(512, a.frame_size)
        U._model.vis.global_.offwidth, U._model.vis.global_.offheight = side, side
        _hr = mujoco.Renderer(U._model, a.frame_size, a.frame_size)
    _hr.update_scene(U._data, camera='front_pixels')
    return _hr.render().copy()


eps, t0 = [], time.time()
for task in range(1, U.num_tasks + 1):
    for ep in range(a.first_ep, a.first_ep + a.episodes):
        seed = a.seed * 10000 + task * 1000 + ep
        if a.seed_per_episode:
            ts = (a.seed if a.torch_seed is None else a.torch_seed) * 100000 + seed
            torch.manual_seed(ts); rng_alloc = np.random.default_rng(1000 + ts)
        goal_o = reset(task % U.num_tasks + 1, seed)[1]['goal'] if 'other' in (a.flow_goal, a.policy_goal) else None
        ob, info = reset(task, seed)
        target = np.stack([U._data.mocap_pos[m].copy() for m in U._cube_target_mocap_ids[:NCUBE]])
        z_rest = cubes_all(info)[:, 2]
        goal = info['goal']
        gl = torch.from_numpy(np.ascontiguousarray(goal_o if a.policy_goal == 'other' else goal)).to(dev)[None]
        zg = encode([goal if a.flow_goal == 'true' else goal_o]) if flow is not None else None
        ZGOAL = encode([goal]) if (LP is not None and a.latent_policy_goal == 'final') else None
        fhist, zctx, actx = [], [], []
        E = None
        if not (a.rule == 'fixed' and a.iters == 0):
            EF = [ob] if a.no_expert else expert(ob, info); E = encode(EF)
            ob, info = reset(task, seed)
        cubes, contacts, replans = [cubes_all(info)], [contact(info)], []
        done, success, queue, k = False, False, [], 0
        step, last_recover, n_recover = 0, -10 ** 9, 0
        if a.save_frames:
            fr_lo, fr_hi, fr_ph = [ob], [hires()], [priv_phase(info, z_rest)]
        while not done:
            if not queue:
                tq = time.time()
                o = torch.from_numpy(np.ascontiguousarray(ob)).to(dev)[None]
                chunk = pol.act(o, gl)[0]
                ph = priv_phase(info, z_rest)
                if E is None:
                    queue = list(chunk.clamp(-1, 1).cpu().numpy())
                    replans.append(dict(phase=ph, iters=0, cost=None))
                else:
                    z0 = encode([ob])
                    if a.recover_waypoints and len(replans) - last_recover >= a.recover_min_gap and ph == 'free':
                        hi = min(len(E), k + a.search + 1)
                        kk = k + int((E[k:hi] - z0).pow(2).sum(-1).argmin())
                        if float((z0[0] - E[min(kk + a.lookahead, len(E) - 1)]).pow(2).sum()) > a.lost_dist:
                            E = encode(expert_from_here(ob, info, 200 - step)); k = 0
                            last_recover = len(replans); n_recover += 1
                    hi = min(len(E), k + a.search + 1)
                    k = k + int((E[k:hi] - z0).pow(2).sum(-1).argmin())
                    zt = E[min(k + a.lookahead, len(E) - 1)]
                    zts = torch.stack([E[min(k + a.lookahead * (h + 1), len(E) - 1)] for h in range(H)])  # oracle path
                    d_or, d_wp_or, spread, mm, eig1 = None, float((z0[0] - zt).pow(2).sum()), None, None, None
                    prior = ((chunk - amean) / astd).reshape(BD)
                    if flow is not None:  # learned waypoint; the oracle one is kept only for diagnostics
                        fhist = (fhist + [z0[0]])[-flow.cfg['history']:]
                        hh = torch.stack([fhist[0]] * (flow.cfg['history'] - len(fhist)) + fhist)[None]
                        n = a.flow_samples
                        with torch.no_grad():
                            zall = flow.sample(hh.expand(n, -1, -1), zg.expand(n, -1), steps=a.flow_steps)  # (n, W, D)
                            zs = zall[:, a.flow_index]
                            if n > 1:
                                dev_ = zs - zs.mean(0)
                                spread = float(dev_.pow(2).sum(-1).mean())
                                med = zs[int(torch.cdist(zs, zs).pow(2).sum(1).argmin())]
                                mm = float((med - zs.mean(0)).pow(2).sum())
                                ev = torch.linalg.eigvalsh(dev_ @ dev_.T)  # same nonzero spectrum as the covariance
                                eig1 = float(ev[-1] / ev.clamp(min=0).sum().clamp(min=1e-12))
                            if a.flow_select == 'mean' or n == 1:
                                zf = zs.mean(0)
                            else:
                                if a.flow_select == 'medoid':
                                    anchor = med
                                else:  # reach: LeWM's predicted outcome of the policy chunk
                                    pc = torch.maximum(torch.minimum(prior, ZHI), ZLO)
                                    anchor = wm.predict(z0[:, None], wm.action_encoder(pc[None, None]))[0, -1]
                                near = (zs - anchor).pow(2).sum(-1).argsort()[:max(1, a.flow_topk)]
                                zf = zs[near].mean(0)
                        d_or = float((zf - zt).pow(2).sum()); zt = zf
                        zts = torch.stack([zf] + [zall[:, h].mean(0) for h in range(1, H)])  # mean of samples per block
                    if a.policy_goal in ('expert', 'nn'):  # the GCBC chases a near goal frame instead of the task goal
                        if a.policy_goal == 'expert':
                            gimg = EF[min(k + a.policy_goal_k, len(EF) - 1)]
                        else:
                            gimg = NN_OBS[int((NN_Z - zts[0].float()).pow(2).sum(-1).argmin())]
                        gl_near = torch.from_numpy(np.ascontiguousarray(gimg)).to(dev)[None]
                        chunk = pol.act(o, gl_near)[0]
                        prior = ((chunk - amean) / astd).reshape(BD)
                    d_wp = float((z0[0] - zt).pow(2).sum())
                    kmax, stop = stop_rule(ph, d_wp, z0, spread)
                    if PN is not None and kmax > 0:  # second image GCBC seeds CEM where it plans
                        if a.gcbc_near_goal == 'nn':
                            gimg_n = NN_OBS[int((NN_Z - zts[0].float()).pow(2).sum(-1).argmin())]
                            gl_n = torch.from_numpy(np.ascontiguousarray(gimg_n)).to(dev)[None]
                        else:
                            gl_n = gl
                        chunk = PN.act(o, gl_n)[0]
                        prior = ((chunk - amean) / astd).reshape(BD)
                    if LP is not None and (a.latent_policy_where == 'all' or kmax > 0):
                        ltgt = zts[:1] if a.latent_policy_goal == 'waypoint' else ZGOAL
                        lchunk = LP.act(z0, ltgt)[0]  # the policy chunk follows the first waypoint (or the task goal)
                        if a.latent_policy_dims == 'all':
                            chunk = lchunk
                        elif a.latent_policy_dims == 'arm':  # arm (dims 0-3) from the latent policy, gripper from the GCBC
                            chunk = torch.cat([lchunk[:, :4], chunk[:, 4:]], 1)
                        else:  # 'gripper': arm from the GCBC, gripper (dim 4) from the latent policy
                            chunk = torch.cat([chunk[:, :4], lchunk[:, 4:]], 1)
                        prior = ((chunk - amean) / astd).reshape(BD)
                    held_now = (ph == 'held' if a.held_from == 'sim' else contact(info) if a.held_from == 'contact'
                                else clf_p(HCLF, z0, d_wp) > a.held_p if HCLF is not None else False)
                    plan.c_prior = None; gplan = gc0 = None
                    if kmax == 0 or a.no_cem:
                        blk, used, c, hist = chunk.clamp(-1, 1).cpu().numpy(), 0, None, []
                    else:
                        pin = a.policy_gripper == 'always' or (a.policy_gripper == 'held' and held_now)
                        assert H == 1 or a.flow_select == 'mean', 'horizon > 1 averages the samples of each waypoint'
                        zctx = (zctx + [z0[0]])[-WMH:]; actx = actx[-(len(zctx) - 1):] if len(zctx) > 1 else []
                        if pin and a.held_grip_close:
                            prior = prior.clone().view(FS, A); prior[:, 4] = (1.0 - amean[4]) / astd[4]; prior = prior.reshape(BD)
                        gplan = True
                        if a.cem_gate == 'cost':  # one extra predictor call: the prior's own cost vs the waypoint
                            pz = torch.maximum(torch.minimum(prior, ZHI), ZLO)
                            with torch.no_grad():
                                gc0 = float((rollout(torch.stack(zctx), torch.stack(actx) if actx else z0.new_zeros(0, BD),
                                                     pz[None, None]) - zts[None]).pow(2).sum(-1).sum(-1)[0])
                            gplan = gc0 > a.cem_gate_thresh
                        elif a.cem_gate == 'random':
                            gplan = bool(rng_alloc.random() < a.cem_gate_p)
                        elif a.cem_gate == 'held':
                            gplan = bool(held_now)
                        if gplan:
                            blk, used, c, hist = plan(torch.stack(zctx), torch.stack(actx) if actx else z0.new_zeros(0, BD),
                                                      zts, prior, kmax, stop, pin)
                        else:
                            blk, used, c, hist = chunk.clamp(-1, 1).cpu().numpy(), 0, None, []
                    queue = list(blk)
                    if kmax == 0 or a.no_cem:
                        zctx = (zctx + [z0[0]])[-WMH:]
                    actx = (actx + [((torch.as_tensor(blk, device=dev, dtype=amean.dtype) - amean) / astd).reshape(BD)])[-max(WMH - 1, 1):]
                    bz = ((torch.as_tensor(blk, device=dev, dtype=amean.dtype) - amean) / astd).reshape(FS, A)
                    pz = torch.maximum(torch.minimum(prior, ZHI), ZLO).reshape(FS, A)
                    diag = dict(would_plan=bool(kmax > 0), dprior=float((bz - pz).pow(2).sum().sqrt()),
                                dprior_arm=float((bz[:, :4] - pz[:, :4]).pow(2).sum().sqrt()),
                                grip_exec=float(np.mean(blk[:, 4])), grip_prior=float(chunk[:, 4].clamp(-1, 1).mean()),
                                c_prior=plan.c_prior, gate_plan=gplan, gate_c0=gc0)
                    replans.append(dict(**diag, phase=ph, iters=used, cost=c, progress=k, d_wp=d_wp,
                                        c1=hist[0] if hist else None, held=bool(held_now), contact=contact(info), d_or=d_or, d_wp_or=d_wp_or, spread=spread, mm=mm, eig1=eig1))
                    if a.save_latents:
                        LAT.append((z0[0].float().cpu().numpy(), d_wp, ph, seed, len(replans) - 1, contact(info),
                                    float(key(info, 'gripper_opening')[0]), d_wp_or))
                if dev == 'mps':
                    torch.mps.synchronize()
                replans[-1]['sec'] = time.time() - tq
            ob, _, term, trunc, info = env.step(queue.pop(0)); step += 1
            if a.save_frames:
                fr_lo.append(ob); fr_hi.append(hires()); fr_ph.append(priv_phase(info, z_rest))
            cubes.append(cubes_all(info)); contacts.append(contact(info))
            success = success or bool(info.get('success', False))
            done = term or trunc
        it = [r['iters'] for r in replans]
        if a.save_frames:
            os.makedirs(a.save_frames, exist_ok=True)
            np.savez_compressed(os.path.join(a.save_frames, f'ep_{seed}.npz'), lo=np.stack(fr_lo), hi=np.stack(fr_hi),
                                phase=np.array(fr_ph), success=success, cubes=np.array(cubes),
                                iters=np.array([r['iters'] for r in replans]), goal=np.asarray(goal),
                                gate_c0=np.array([np.nan if r.get('gate_c0') is None else r['gate_c0'] for r in replans]))
        eps.append(dict(task=task, seed=seed, success=success, steps=len(cubes) - 1,
                        phase=furthest_phase(np.array(cubes), contacts, target, z_rest, success),
                        replans=len(replans), recoveries=n_recover, iters_total=int(sum(it)), rollouts=int(sum(it) * S),
                        plan_sec=float(sum(r['sec'] for r in replans)), replan_log=replans))
    sel = [e for e in eps if e['task'] == task]
    print(f'task {task}: success {np.mean([e["success"] for e in sel])*100:.0f}%  '
          f'mean iters/replan {np.sum([e["iters_total"] for e in sel])/np.sum([e["replans"] for e in sel]):.2f}  '
          f'({time.time()-t0:.0f}s)', flush=True)

tot_rep = sum(e['replans'] for e in eps)
summary = dict(success=100 * float(np.mean([e['success'] for e in eps])), n=len(eps),
               per_task={t: 100 * float(np.mean([e['success'] for e in eps if e['task'] == t])) for t in range(1, U.num_tasks + 1)},
               iters_per_replan=sum(e['iters_total'] for e in eps) / tot_rep,
               rollouts_per_episode=float(np.mean([e['rollouts'] for e in eps])),
               plan_sec_per_episode=float(np.mean([e['plan_sec'] for e in eps])),
               replans_per_episode=tot_rep / len(eps),
               furthest_phase={p: sum(e['phase'] == p for e in eps) for p in ['approach', 'grasp', 'lift', 'carry', 'place', 'success']},
               iters_by_phase={p: float(np.mean([r['iters'] for e in eps for r in e['replan_log'] if r['phase'] == p] or [np.nan]))
                               for p in ['free', 'near', 'held']})
print(json.dumps(summary, indent=1))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(summary=summary, args=vars(a), episodes=eps), open(a.out, 'w'))
if a.save_latents and LAT:
    succ = {e['seed']: e['success'] for e in eps}
    np.savez_compressed(a.save_latents, z=np.stack([l[0] for l in LAT]), d_wp=np.array([l[1] for l in LAT]),
                        phase=np.array([l[2] for l in LAT]), seed=np.array([l[3] for l in LAT]),
                        idx=np.array([l[4] for l in LAT]), contact=np.array([l[5] for l in LAT]),
                        opening=np.array([l[6] for l in LAT]), d_wp_or=np.array([l[7] for l in LAT]), success=np.array([succ[l[3]] for l in LAT]))
print('CLOSED_LOOP_DONE', flush=True)
