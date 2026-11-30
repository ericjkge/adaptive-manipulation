"""Does planning compute matter, and where? Per-phase compute-response of the low level, one block from expert states.

Same hops as phase_hops.py: for every episode of the official tasks the scripted expert (noise 0) is run from the reset,
and for every block start t along its path the env is put back in the expert state at t; the controller executes ONE
block (5 actions) aimed at the expert frame t+5 (the oracle waypoint of the 1-block benchmark). Hop success = cube within
--cube-tol AND end-effector within --ee-tol of the expert's own state at t+5. Phases as in phase_hops.py.

Compute budgets come from one CEM run per hop and setting, truncated: a K-iteration CEM is exactly the first K iterations
of a 30-iteration run (same sampling, same RNG stream), so the block a K-iteration planner would execute is read off
iteration K. Budgets therefore share random numbers, which makes budget-vs-budget differences low-variance.
For every K in --report-iters and every setting we execute, for real:
  final : lowest predicted-cost candidate of iteration K (what eval_hierarchical.py --execute best runs)
  sofar : lowest predicted-cost candidate over iterations 1..K (an anytime variant; never worse in predicted cost)
Settings (--settings): mix<S> = CEM + policy proposals with S samples (2/3 of them policy proposals, top S/10), as in
the 23% benchmark controller at S=300; cem<S> = plain CEM; bon<S> = best-of-N control: the same proposal distribution
as mix<S> at iteration 1 (policy neighbourhood + N(0,1)), redrawn every iteration but NEVER refit, so 'sofar' at K is
best-of-(K*S) random proposals at matched rollouts. Plus 'policy' (the GCBC chunk alone, zero rollouts).
Per executed block we record: hop success, cube / end-effector error vs the expert, predicted latent cost (what CEM
optimises), actual latent cost ||enc(real frame after the block) - z_wp||^2 and model error ||z_pred - enc(real)||^2.
Per hop we also record decision-time signals a gate could use (latent distance to the waypoint, the policy chunk's
predicted cost, the cost after 1 iteration, the elite spread), and the privileged gripper/cube state for labels.

State restore: a full MjData copy (mj_copyData) snapshotted at every step of the expert run
instead of reset+replay; checked against the expert's recorded cube/arm state at t and after replaying the expert's
own block (both must match exactly, tolerance 1e-9 m), so a restore bug cannot pass silently.
Usage: python compute_hops.py --lewm lewm.pt --gcbc policy_chunk5.pt --episodes 20 --out results/compute_hops.json
"""
import os, sys, json, time, argparse
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np
import torch
import mujoco

sys.path.insert(0, os.environ.get('LEWM_REPO', '/workspace/le-wm'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogbench  # noqa: E402
from ogbench.manipspace import lie  # noqa: E402
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle  # noqa: E402
from common import to_model_pixels  # noqa: E402
from train_policy import GCBCPolicy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--env', default='visual-cube-single-v0')
ap.add_argument('--lewm', required=True)
ap.add_argument('--gcbc', required=True)
ap.add_argument('--episodes', type=int, default=20, help='per task')
ap.add_argument('--first-ep', type=int, default=0)
ap.add_argument('--tasks', type=int, nargs='*', default=None)
ap.add_argument('--settings', nargs='+', default=['mix300', 'mix100', 'mix30', 'cem300', 'bon300'])
ap.add_argument('--iters', type=int, default=30)
ap.add_argument('--report-iters', type=int, nargs='+', default=[1, 2, 3, 5, 10, 20, 30])
ap.add_argument('--policy-frac', type=float, default=2 / 3, help='fraction of samples that are policy proposals (200/300)')
ap.add_argument('--policy-std', type=float, default=0.3)
ap.add_argument('--cube-tol', type=float, default=0.01)
ap.add_argument('--ee-tol', type=float, default=0.02)
ap.add_argument('--lift', type=float, default=0.01)
ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'mps')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
dev = a.device
assert max(a.report_iters) <= a.iters

env = ogbench.make_env_and_datasets(a.env.replace('-v0', '-play-v0'), env_only=True)
U = env.unwrapped
ck = torch.load(a.lewm, map_location='cpu', weights_only=False)
wm = ck['model'].to(dev).eval()
amean, astd = ck['action_mean'].to(dev), ck['action_std'].to(dev)
FS = ck['frameskip']; A = len(amean); BD = FS * A
ZLO = ((-1 - amean) / astd).repeat(FS); ZHI = ((1 - amean) / astd).repeat(FS)
g = torch.load(a.gcbc, map_location='cpu', weights_only=False)
assert g['chunk'] == FS, 'policy must output exactly one block'
pol = GCBCPolicy(g['action_dim'], g['chunk']).to(dev).eval(); pol.load_state_dict(g['state_dict'])


def key(info, suffix, n=None):
    ks = [k for k in info if k.endswith(suffix)]
    assert ks, f'no info key ending in {suffix}: {sorted(info)}'
    v = np.asarray(info[ks[0]], dtype=np.float64).reshape(-1)
    return v[:n] if n else v


cube = lambda info: key(info, 'block_0_pos', 3)
ee = lambda info: key(info, 'effector_pos', 3)
contact = lambda info: float(key(info, 'gripper_contact')[0]) > 0.5
opening = lambda info: float(key(info, 'gripper_opening')[0])


def snapshot():
    """Full MjData copy. (mj_setState + mj_forward is NOT exact here: after mj_step, site positions are those of the
    last substep's start, and set_control reads them, so recomputing them changes the next controls.)"""
    d = mujoco.MjData(U._model)
    mujoco.mj_copyData(d, U._model, U._data)
    return d


def restore(d):
    mujoco.mj_copyData(U._data, U._model, d)


def run_block(s, block):
    """Restore state s, execute the block's actions; return (last frame, info)."""
    restore(s)
    for act in block:  # unwrapped: no wrapper transforms observations, and the TimeLimit counter must not advance
        ob, _, _, _, info = U.step(act)
    return ob, info


@torch.no_grad()
def encode(frames):
    x = torch.from_numpy(np.ascontiguousarray(np.stack(frames))).to(dev)
    return torch.cat([wm.encode({'pixels': to_model_pixels(x[i:i + 256][:, None])})['emb'][:, 0]
                      for i in range(0, len(x), 256)])


@torch.no_grad()
def predict(z0, cand):  # cand (S, BD) z-scored -> (S, D) predicted latent one block later (1-frame history)
    return wm.predict(z0.expand(len(cand), 1, -1), wm.action_encoder(cand[:, None]))[:, -1]


to_env = lambda zb: (zb.view(FS, A) * astd + amean).clamp(-1, 1).cpu().numpy()


@torch.no_grad()
def cem_trace(z0, zt, S, prior, refit=True):
    """One CEM run (as eval_hierarchical.plan, horizon 1). Returns, per iteration k=1..iters, the final-iteration
    argmin and the best-so-far candidate with their predicted costs, plus per-iteration elite-cost stats."""
    n_pol = int(round(a.policy_frac * S)) if prior is not None else 0
    topk = max(2, S // 10)
    mean = torch.zeros(BD, device=dev); std = torch.ones_like(mean)
    best_c, best_x, out = float('inf'), None, []
    for k in range(a.iters):
        cand = mean + std * torch.randn(S, BD, device=dev); cand[0] = mean
        if prior is not None:
            cand[:n_pol] = prior + a.policy_std * torch.randn(n_pol, BD, device=dev); cand[0] = prior
        cand = torch.maximum(torch.minimum(cand, ZHI), ZLO)
        cost = (predict(z0, cand) - zt).pow(2).sum(-1)
        i = int(cost.argmin()); c = float(cost[i])
        if c < best_c:
            best_c, best_x = c, cand[i].clone()
        idx = cost.topk(topk, largest=False).indices
        elite = cand[idx]
        out.append(dict(final_x=cand[i].clone(), final_c=c, sofar_x=best_x, sofar_c=best_c,
                        elite_mean_c=float(cost[idx].mean()), elite_std=float(elite.std(0).mean())))
        if refit:
            mean, std = elite.mean(0), elite.std(0)
    return out


def label(infos, t, z_rest):  # identical to phase_hops.label
    up = lambda i: cube(infos[i])[2] > z_rest + a.lift
    lifted = [i for i in range(len(infos)) if up(i)]
    if not lifted:
        return None
    u0, u1 = up(t), up(t + FS)
    if u0 and u1: return 'carry'
    if not u0 and u1: return 'lift'
    if u0 and not u1: return 'place'
    touch = any(contact(infos[i]) for i in range(t, t + FS + 1))
    if t + FS <= lifted[0]:
        return 'grasp' if touch else 'approach'
    if t >= lifted[-1]:
        return 'release' if touch else 'retreat'
    return None


def reset(task, seed):
    np.random.seed(seed)
    return env.reset(options=dict(task_id=task, render_goal=False), seed=seed)


def expert(task, seed):  # identical rollout to phase_hops.expert, plus a physics snapshot at every step
    ob, info = reset(task, seed)
    oracle = CubePlanOracle(env=env, noise=0.0)
    mid = U._cube_target_mocap_ids[0]
    oi = dict(info)
    oi['privileged/target_block'] = 0
    oi['privileged/target_block_pos'] = U._data.mocap_pos[mid].copy()
    oi['privileged/target_block_yaw'] = np.array([lie.SO3(wxyz=U._data.mocap_quat[mid]).compute_yaw_radians()])
    oracle.reset(ob, oi)
    obs, infos, acts, snaps, ok, cur = [ob], [info], [], [snapshot()], False, oi
    for _ in range(200):
        act = oracle.select_action(ob, cur)
        ob, _, term, trunc, cur = env.step(act)
        obs.append(ob); infos.append(cur); acts.append(act); snaps.append(snapshot())
        ok = ok or bool(cur.get('success', False))
        if oracle.done or trunc:
            break
    return obs, infos, np.array(acts), snaps, ok, info['goal']


settings = []
for s in a.settings:
    kind, S = s[:3], int(s[3:])
    assert kind in ('mix', 'cem', 'bon'), s
    settings.append((s, kind, S))
torch.manual_seed(a.seed)
hops, bad_restore, t0 = [], [], time.time()
tasks = a.tasks or list(range(1, U.num_tasks + 1))
for task in tasks:
    for ep in range(a.first_ep, a.first_ep + a.episodes):
        seed = a.seed * 10000 + task * 1000 + ep
        obs, infos, acts, snaps, ok, goal = expert(task, seed)
        if not ok:
            continue
        z_rest = cube(infos[0])[2]
        E = encode(obs)
        gl = torch.from_numpy(np.ascontiguousarray(goal)).to(dev)[None]
        for t in range(0, len(acts) - FS + 1, FS):
            ph = label(infos, t, z_rest)
            if ph is None:
                continue
            # restore check: state at t, and the expert's own block reproduces the expert state at t+5
            restore(snaps[t])
            info_r = U.compute_ob_info()
            d0 = max(np.abs(cube(info_r) - cube(infos[t])).max(), np.abs(ee(info_r) - ee(infos[t])).max())
            _, info_e = run_block(snaps[t], acts[t:t + FS])
            d1 = max(np.abs(cube(info_e) - cube(infos[t + FS])).max(), np.abs(ee(info_e) - ee(infos[t + FS])).max())
            if max(d0, d1) > 1e-9:
                bad_restore.append(dict(task=task, ep=ep, t=t, d0=float(d0), d1=float(d1)))
                continue
            z0, zt = E[t:t + 1], E[t + FS]
            o = torch.from_numpy(np.ascontiguousarray(obs[t])).to(dev)[None]
            pchunk = pol.act(o, gl)[0]
            prior = torch.maximum(torch.minimum(((pchunk - amean) / astd).reshape(BD), ZHI), ZLO)
            c_pol = float((predict(z0, prior[None]) - zt).pow(2).sum(-1))
            # candidate blocks to execute: name -> (z-scored block, predicted cost)
            blocks = {'policy': (prior, c_pol)}
            traces = {}
            for name, kind, S in settings:
                tr = cem_trace(z0, zt, S, None if kind == 'cem' else prior, refit=kind != 'bon')
                traces[name] = tr
                for K in a.report_iters:
                    r = tr[K - 1]
                    blocks[f'{name}/final/{K}'] = (r['final_x'], r['final_c'])
                    blocks[f'{name}/sofar/{K}'] = (r['sofar_x'], r['sofar_c'])
            # execute each distinct block once
            uniq, keys_of = [], {}
            for name, (x, c) in blocks.items():
                for j, (ux, _) in enumerate(uniq):
                    if torch.equal(ux, x):
                        keys_of[name] = j; break
                else:
                    keys_of[name] = len(uniq); uniq.append((x, c))
            res_u, frames = [], []
            for x, c in uniq:
                ob2, info2 = run_block(snaps[t], to_env(x))
                frames.append(ob2)
                res_u.append(dict(cube_err=float(np.linalg.norm(cube(info2) - cube(infos[t + FS]))),
                                  ee_err=float(np.linalg.norm(ee(info2) - ee(infos[t + FS]))),
                                  grip_err=abs(opening(info2) - opening(infos[t + FS])), contact=contact(info2)))
            za = encode(frames)
            zp = predict(z0, torch.stack([x for x, _ in uniq]))
            act_c = (za - zt).pow(2).sum(-1).tolist(); merr = (zp - za).pow(2).sum(-1).tolist()
            rec = dict(task=task, ep=ep, t=t, phase=ph, n_unique=len(uniq),
                       signals=dict(d_wp=float((z0 - zt).pow(2).sum()), c_pol=c_pol,
                                    **{f'{n}_c1': traces[n][0]['final_c'] for n, _, _ in settings},
                                    **{f'{n}_elite_std1': traces[n][0]['elite_std'] for n, _, _ in settings},
                                    **{f'{n}_elite_c': [round(r['elite_mean_c'], 3) for r in traces[n]] for n, _, _ in settings}),
                       state=dict(contact=contact(infos[t]), opening=opening(infos[t]),
                                  cube_z=float(cube(infos[t])[2] - z_rest),
                                  ee_cube=float(np.linalg.norm(ee(infos[t]) - cube(infos[t])))),
                       res={})
            for name, j in keys_of.items():
                r = res_u[j]
                rec['res'][name] = dict(ok=bool(r['cube_err'] <= a.cube_tol and r['ee_err'] <= a.ee_tol),
                                        cube_err=r['cube_err'], ee_err=r['ee_err'], grip_err=r['grip_err'],
                                        contact=r['contact'], pred=float(uniq[j][1]),
                                        actual=float(act_c[j]), model_err=float(merr[j]))
            hops.append(rec)
        print(f'task {task} ep {ep}: {len(hops)} hops, bad restores {len(bad_restore)} ({time.time()-t0:.0f}s)', flush=True)

# ---------------------------------------------------------------- summary
PH = ['approach', 'grasp', 'lift', 'carry', 'place', 'release', 'retreat', 'all']
names = list(hops[0]['res'].keys()) if hops else []
summary = {}
for ph in PH:
    hs = [h for h in hops if ph == 'all' or h['phase'] == ph]
    if not hs:
        continue
    summary[ph] = dict(n=len(hs), **{nm: dict(success=100 * float(np.mean([h['res'][nm]['ok'] for h in hs])),
                                              pred=float(np.median([h['res'][nm]['pred'] for h in hs])),
                                              actual=float(np.median([h['res'][nm]['actual'] for h in hs])),
                                              model_err=float(np.median([h['res'][nm]['model_err'] for h in hs])),
                                              cube_cm=100 * float(np.median([h['res'][nm]['cube_err'] for h in hs])),
                                              ee_cm=100 * float(np.median([h['res'][nm]['ee_err'] for h in hs])))
                                     for nm in names})
for ph, s in summary.items():
    print(f'\n== {ph} (n={s["n"]})')
    for nm in names:
        r = s[nm]
        print(f'  {nm:22s} succ {r["success"]:5.1f}  pred {r["pred"]:7.2f}  actual {r["actual"]:7.2f}  '
              f'model_err {r["model_err"]:7.2f}  cube {r["cube_cm"]:5.2f}cm  ee {r["ee_cm"]:5.2f}cm')
print(f'bad restores: {len(bad_restore)}')
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(summary=summary, args=vars(a), hops=hops, bad_restore=bad_restore), open(a.out, 'w'))
print('COMPUTE_HOPS_DONE', flush=True)
