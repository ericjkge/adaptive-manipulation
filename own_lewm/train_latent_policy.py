"""Latent waypoint-following policy (inverse dynamics in frozen LeWM latent space).

Given the current latent z_t and a target latent z_{t+offset} (default offset = 5 = one LeWM block, the spacing of the
flow waypoints), predict the `chunk` actions taken from t. At test time the target is the t+5 flow waypoint, so the
policy's goal is always one block away, matching training (unlike the image GCBC, whose training goals are anywhere
ahead and whose test goal is the task's final scene).

Data: every frame of the OGBench play dataset, encoded once with the frozen LeWM encoder (same cache code as
train_waypoint_flow.py). Model: MLP on [n(z_t), n(z_goal), n(z_goal) - n(z_t)] (latents z-scored with dataset
statistics) -> z-scored action chunk, MSE loss (as in train_policy.py). The checkpoint stores the latent and action
statistics, so `LatentPolicy.act(z, g)` takes raw latents and returns a raw-scale chunk in [-1, 1].
"""
import os, sys, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get('LEWM_REPO', '/workspace/le-wm'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class LatentPolicy(nn.Module):
    def __init__(self, D=192, action_dim=5, chunk=5, width=512, depth=3):
        super().__init__()
        self.cfg = dict(D=D, action_dim=action_dim, chunk=chunk, width=width, depth=depth)
        layers, d = [], 3 * D
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.GELU()]; d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, chunk * action_dim))
        for n, v in [('zmean', torch.zeros(D)), ('zstd', torch.ones(D)), ('amean', torch.zeros(action_dim)),
                     ('astd', torch.ones(action_dim))]:
            self.register_buffer(n, v)
        self.action_dim, self.chunk = action_dim, chunk

    def forward(self, zn, gn):
        """zn, gn: z-scored latents (B, D). Returns the z-scored action chunk (B, chunk, action_dim)."""
        return self.net(torch.cat([zn, gn, gn - zn], -1)).view(-1, self.chunk, self.action_dim)

    @torch.no_grad()
    def act(self, z, g):
        """Raw latents (B, D) -> raw-scale action chunk (B, chunk, action_dim), clipped to [-1, 1]."""
        n = lambda x: (x.float() - self.zmean) / self.zstd
        return (self(n(z), n(g)) * self.astd + self.amean).clamp(-1, 1)


def main():
    from common import load_split, action_stats, to_model_pixels
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='visual-cube-single-play-v0')
    ap.add_argument('--lewm', required=True)
    ap.add_argument('--out', default='/workspace/runs/latpol')
    ap.add_argument('--offset', type=int, default=5, help='target latent is z_{t+offset} (5 = one LeWM block)')
    ap.add_argument('--goal-max', type=int, default=0, help='>offset: target z_{t+d} with d uniform in [offset, goal_max] (clamped to '
                    'the trajectory end), i.e. a goal-conditioned latent IDM; 0: d = offset (waypoint follower)')
    ap.add_argument('--chunk', type=int, default=5)
    ap.add_argument('--steps', type=int, default=100_000)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--final-lr', type=float, default=3e-5)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    dev = 'cuda'
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, 'log.txt'), 'a')
    def P(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()

    ck = torch.load(a.lewm, map_location=dev, weights_only=False)
    wm = ck['model'].to(dev).eval()

    def data(split):
        """Latents (cached), actions and trajectory ends of one split."""
        path = os.path.join(a.out, f'latents_{split}.pt')
        d = load_split(a.dataset, split, dev)
        if os.path.exists(path):
            z = torch.load(path, map_location=dev)['z']
        else:
            zs = []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                for i in range(0, len(d['obs']), 2048):
                    zs.append(wm.encode({'pixels': to_model_pixels(d['obs'][i:i + 2048][:, None])})['emb'][:, 0].float())
            z = torch.cat(zs); torch.save({'z': z}, path)
        out = dict(z=z, act=d['act'], ep_end=d['ep_end'])
        del d; torch.cuda.empty_cache()
        return out

    t0 = time.time()
    tr, va = data('train'), data('val')
    P(f'latents: train {tuple(tr["z"].shape)} val {tuple(va["z"].shape)} ({time.time()-t0:.0f}s)')
    C, O = a.chunk, a.offset
    assert O >= C, 'the target must be at or after the end of the chunk'
    zmean, zstd = tr['z'].mean(0), tr['z'].std(0)
    amean, astd = action_stats(tr['act'], tr['ep_end'])
    # t + O <= ep_end keeps the target inside the trajectory; with O >= C the C actions t..t+C-1 are then all valid
    starts = lambda d: (lambda i: i[i + O <= d['ep_end']])(torch.arange(len(d['z']), device=dev))
    tr_s, va_s = starts(tr), starts(va)

    def batch(d, s_all, B, gen=None):
        t = s_all[torch.randint(len(s_all), (B,), device=dev, generator=gen)]
        n = lambda z: (z - zmean) / zstd
        acts = d['act'][t[:, None] + torch.arange(C, device=dev)[None]]
        off = torch.full_like(t, O)
        if a.goal_max > O:
            off = (O + torch.randint(a.goal_max - O + 1, (len(t),), device=dev, generator=gen)).minimum(d['ep_end'][t] - t)
        return n(d['z'][t]), n(d['z'][t + off]), (acts - amean) / astd

    pol = LatentPolicy(D=tr['z'].shape[1], action_dim=tr['act'].shape[1], chunk=C).to(dev)
    pol.zmean.copy_(zmean); pol.zstd.copy_(zstd); pol.amean.copy_(amean); pol.astd.copy_(astd)
    opt = torch.optim.AdamW(pol.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.final_lr)
    P(f'latent policy params {sum(p.numel() for p in pol.parameters())/1e6:.2f}M, train starts {len(tr_s)}, '
      f'offset {O}, chunk {C}')

    @torch.no_grad()
    def val():
        pol.eval(); g = torch.Generator(device=dev).manual_seed(1); ls, ls0, lsg = [], [], []
        for _ in range(20):
            zn, gn, ac = batch(va, va_s, 1024, g)
            ls.append(F.mse_loss(pol(zn, gn), ac).item())
            ls0.append(F.mse_loss(torch.zeros_like(ac), ac).item())  # predict the mean action
            lsg.append(F.mse_loss(pol(zn, gn[torch.randperm(len(gn), device=dev, generator=g)]), ac).item())  # wrong goal
        pol.train(); return float(np.mean(ls)), float(np.mean(ls0)), float(np.mean(lsg))

    t0 = time.time()
    for step in range(1, a.steps + 1):
        zn, gn, ac = batch(tr, tr_s, a.batch)
        loss = F.mse_loss(pol(zn, gn), ac)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 5000 == 0:
            P(f'step {step} loss {loss.item():.4f} {(time.time()-t0)/60:.1f} min')
        if step % 25_000 == 0 or step == a.steps:
            v, v0, vg = val()
            P(f'== step {step} val mse {v:.4f} (mean-action {v0:.4f}, shuffled goal {vg:.4f})')
    torch.save({'state_dict': pol.state_dict(), 'cfg': pol.cfg, 'offset': O, 'goal_max': a.goal_max, 'step': a.steps, 'args': vars(a)},
               os.path.join(a.out, 'latpol.pt'))
    P('TRAIN_DONE')


if __name__ == '__main__':
    main()
