"""Renders the images, frame sequences and model demos used by the project guide page.

Writes into OUTDIR: scene renders (cameras, depth, segmentation), the 5 evaluation tasks' start and goal observations,
a scripted-expert episode (192 px renders + 64 px observations + per-step phase + actions), a 2-D PCA map of the
expert's LeWM latents, LeWM "imagination" rollouts (nearest real frame to each predicted latent), per-iteration CEM
cost curves from the hop study, and model/simulator facts (media.json).
Usage: MUJOCO_GL=glfw LEWM_REPO=... python make_guide_media.py OUTDIR [--hops results/compute/compute_hops_ep20-39.json]
"""
import os, sys, json, argparse
import numpy as np
import torch
import mujoco
from PIL import Image

sys.path.insert(0, os.environ.get('LEWM_REPO', '/workspace/le-wm'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ogbench  # noqa: E402
from ogbench.manipspace import lie  # noqa: E402
from ogbench.manipspace.oracles.plan.cube_plan import CubePlanOracle  # noqa: E402
from common import to_model_pixels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--lewm', default='../../ckpt/own_lewm/lewm.pt')
ap.add_argument('--hops', default='results/compute/compute_hops_ep20-39.json')
ap.add_argument('--task', type=int, default=1)
ap.add_argument('--seed', type=int, default=1000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
save = lambda arr, name, **kw: Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(os.path.join(a.out, name), **kw)

env = ogbench.make_env_and_datasets('visual-cube-single-play-v0', env_only=True)
U = env.unwrapped
M = {}


def reset(task, seed):
    np.random.seed(seed)
    return env.reset(options=dict(task_id=task, render_goal=True), seed=seed)


def cube(info):
    return np.asarray(info['privileged/block_0_pos'], dtype=np.float64)


def ee(info):
    return np.asarray(info['proprio/effector_pos'], dtype=np.float64)


# ------------------------------------------------------------------ simulator facts
ob, info = reset(a.task, a.seed)
m = U._model
names = lambda kind, n: [mujoco.mj_id2name(m, kind, i) for i in range(n)]
M['sim'] = dict(physics_timestep=float(m.opt.timestep), control_timestep=0.05,
                substeps=int(round(0.05 / m.opt.timestep)), nbody=int(m.nbody), njnt=int(m.njnt), ngeom=int(m.ngeom),
                nu=int(m.nu), nmocap=int(m.nmocap), cameras=names(mujoco.mjtObj.mjOBJ_CAMERA, m.ncam),
                actuators=names(mujoco.mjtObj.mjOBJ_ACTUATOR, m.nu), obs_shape=list(ob.shape),
                action_low=env.action_space.low.tolist(), action_high=env.action_space.high.tolist(),
                info_keys=sorted(k for k in info.keys()))

# ------------------------------------------------------------------ scene renders
m.vis.global_.offwidth, m.vis.global_.offheight = 640, 640
R = mujoco.Renderer(m, 360, 480)
for cam in M['sim']['cameras']:
    R.update_scene(U._data, camera=cam); save(R.render(), f'cam_{cam}.jpg', quality=88)
R2 = mujoco.Renderer(m, 256, 256)
R2.update_scene(U._data, camera='front_pixels'); rgb = R2.render().copy(); save(rgb, 'view_256.png')
R2.enable_depth_rendering(); R2.update_scene(U._data, camera='front_pixels'); d = R2.render().copy(); R2.disable_depth_rendering()
d = (d - d.min()) / (np.percentile(d, 99) - d.min() + 1e-9); save((np.clip(1 - d, 0, 1) * 255)[..., None].repeat(3, -1), 'view_depth.png')
R2.enable_segmentation_rendering(); R2.update_scene(U._data, camera='front_pixels'); seg = R2.render()[..., 0].copy()
R2.disable_segmentation_rendering()
rng = np.random.default_rng(3); pal = rng.integers(40, 230, size=(seg.max() + 2, 3)); pal[0] = 30
save(pal[seg + 1], 'view_seg.png')
save(ob, 'obs64.png'); save(info['goal'], 'goal64.png')

# ------------------------------------------------------------------ the 5 evaluation tasks
for t in range(1, U.num_tasks + 1):
    o, i = reset(t, t * 1000)
    save(o, f'task{t}_start.png'); save(i['goal'], f'task{t}_goal.png')


# ------------------------------------------------------------------ scripted expert episode
def expert_episode(task, seed):
    ob, info = reset(task, seed)
    oracle = CubePlanOracle(env=env, noise=0.0)
    mid = U._cube_target_mocap_ids[0]
    oi = dict(info)
    oi['privileged/target_block'] = 0
    oi['privileged/target_block_pos'] = U._data.mocap_pos[mid].copy()
    oi['privileged/target_block_yaw'] = np.array([lie.SO3(wxyz=U._data.mocap_quat[mid]).compute_yaw_radians()])
    oracle.reset(ob, oi)
    lo, hi, acts, infos, cur = [ob], [], [], [info], oi
    R2.update_scene(U._data, camera='front_pixels'); hi.append(R2.render().copy())
    for _ in range(200):
        act = oracle.select_action(ob, cur)
        ob, _, term, trunc, cur = env.step(act)
        lo.append(ob); acts.append(np.asarray(act, dtype=np.float32)); infos.append(cur)
        R2.update_scene(U._data, camera='front_pixels'); hi.append(R2.render().copy())
        if oracle.done or term or trunc:
            break
    return lo, hi, np.stack(acts), infos


lo, hi, acts, infos = expert_episode(a.task, a.seed)
z_rest = cube(infos[0])[2]
ph, lifted_once = [], False
for i in infos:
    c, e = cube(i), ee(i); up = c[2] > z_rest + 0.01; contact = float(i['proprio/gripper_contact'][0]) > 0.5
    lifted_once |= up
    ph.append('carry' if up else ('place' if lifted_once else ('grasp' if contact or np.linalg.norm(e - c) < 0.02 else 'approach')))
N = len(lo)
step = 2
idx = list(range(0, N, step))
cols = 10
rows = (len(idx) + cols - 1) // cols
S = 160
sheet = np.full((rows * S, cols * S, 3), 255, np.uint8)
for j, t in enumerate(idx):
    im = np.asarray(Image.fromarray(hi[t]).resize((S, S), Image.BILINEAR))
    sheet[(j // cols) * S:(j // cols + 1) * S, (j % cols) * S:(j % cols + 1) * S] = im
save(sheet, 'expert_sprite.jpg', quality=82)
lsheet = np.zeros((rows * 64, cols * 64, 3), np.uint8)
for j, t in enumerate(idx):
    lsheet[(j // cols) * 64:(j // cols + 1) * 64, (j % cols) * 64:(j % cols + 1) * 64] = lo[t]
save(lsheet, 'expert_sprite64.png')
M['expert'] = dict(task=a.task, seed=a.seed, steps=N - 1, frame_step=step, cols=cols, size=S, frames=len(idx),
                   phase=[ph[t] for t in idx], success=bool(infos[-1].get('success', False)),
                   actions_first=acts[:12].round(3).tolist(),
                   cube_z=[round(float(cube(infos[t])[2] - z_rest) * 100, 2) for t in range(N)],
                   gripper=[round(float(infos[t]['proprio/gripper_opening']), 3) for t in range(N)],
                   phase_all=ph)
# a few key frames for the dataset / hindsight-goal figure
for t in [0, 10, 20, 30, 40, min(60, N - 1), N - 1]:
    save(lo[t], f'exp_{t:03d}.png')

# ------------------------------------------------------------------ LeWM latents: PCA map + imagination
ck = torch.load(a.lewm, map_location='cpu', weights_only=False)
wm = ck['model'].to(dev).eval()
amean, astd = ck['action_mean'].to(dev), ck['action_std'].to(dev)


@torch.no_grad()
def encode(frames):
    x = torch.from_numpy(np.ascontiguousarray(np.stack(frames))).to(dev)
    return torch.cat([wm.encode({'pixels': to_model_pixels(x[i:i + 256][:, None])})['emb'][:, 0] for i in range(0, len(x), 256)])


E = encode(lo)
Ec = (E - E.mean(0)).float().cpu().numpy()
U_, S_, Vt = np.linalg.svd(Ec, full_matrices=False)
P = Ec @ Vt[:2].T
M['latent_map'] = dict(xy=P.round(3).tolist(), phase=ph, var_explained=(S_[:2] ** 2 / (S_ ** 2).sum()).round(3).tolist(),
                       dim=int(E.shape[1]))


@torch.no_grad()
def rollout(z, blocks):
    out = []
    for b in blocks:
        zb = ((torch.as_tensor(b, device=dev) - amean) / astd).reshape(1, -1)
        z = wm.predict(z.view(1, 1, -1), wm.action_encoder(zb[:, None]))[:, -1]
        out.append(z[0])
    return out


demos = []
gen = np.random.default_rng(0)
for t0 in [0, 25, 45]:
    if t0 + 20 >= len(acts):
        continue
    blocks = [acts[t0 + 5 * k:t0 + 5 * k + 5] for k in range(4)]
    rand = [gen.uniform(-1, 1, size=(5, 5)).astype(np.float32) for _ in range(4)]
    res = {}
    for name, bl in [('expert', blocks), ('random', rand)]:
        zs = rollout(E[t0], bl)
        res[name] = [dict(k=k + 1, nearest=int((E - z).pow(2).sum(-1).argmin()),
                          err=round(float((z - E[t0 + 5 * (k + 1)]).pow(2).sum()), 3)) for k, z in enumerate(zs)]
    demos.append(dict(t0=t0, truth=[t0 + 5 * (k + 1) for k in range(4)], **res))
    for k in range(4):
        save(lo[t0 + 5 * (k + 1)], f'img_true_{t0}_{k + 1}.png')
        save(lo[res['expert'][k]['nearest']], f'img_pred_{t0}_{k + 1}.png')
        save(lo[res['random'][k]['nearest']], f'img_rand_{t0}_{k + 1}.png')
    save(lo[t0], f'img_start_{t0}.png')
M['imagination'] = demos

# ------------------------------------------------------------------ CEM cost per iteration (from the hop study)
if os.path.exists(a.hops):
    H = json.load(open(a.hops))['hops']
    curves = {}
    for p in ['approach', 'grasp', 'lift', 'carry']:
        hs = [h for h in H if h['phase'] == p]
        for s in ['mix300', 'bon300', 'cem300']:
            arr = np.array([h['signals'][f'{s}_elite_c'] for h in hs])
            curves[f'{p}/{s}'] = np.median(arr / arr[:, :1], 0).round(4).tolist()
    M['cem_curves'] = curves

json.dump(M, open(os.path.join(a.out, 'media.json'), 'w'))
print(json.dumps({k: (v if k == 'sim' else '...') for k, v in M.items()}, indent=1)[:3000])
print('expert steps', N - 1, 'success', M['expert']['success'], 'imagination', [(d['t0'], [r['nearest'] for r in d['expert']]) for d in demos])
