"""Offline: waypoint accuracy vs goal distance. For validation states t, give each flow model a goal latent d steps ahead in the
same trajectory (d in buckets up to 800), sample 16 waypoints, and measure ||mean waypoint - z_{t+5}||^2. Also: the same with the
goal latent from a random other validation frame (wrong goal), and copying the current latent. Models: Eric's (goal anywhere)
and goals-within-50. Usage: python diag_goaldist.py VAL_LATENTS FLOW_A FLOW_B"""
import sys, torch
sys.path.insert(0, '.')
from train_waypoint_flow import WaypointFlow
from common import load_split
dev = 'cuda'; torch.manual_seed(0)
z = torch.load(sys.argv[1], map_location=dev)['z']
ee = load_split('visual-cube-single-play-v0', 'val', 'cpu')['ep_end'].to(dev)
idx = torch.arange(len(z), device=dev); st = torch.ones_like(idx, dtype=torch.bool); st[1:] = ee[:-1] == idx[:-1]
start = torch.cummax(torch.where(st, idx, torch.zeros_like(idx)), 0).values
def load(p):
    c = torch.load(p, map_location=dev, weights_only=False); m = WaypointFlow(**c['cfg']).to(dev).eval(); m.load_state_dict(c['state_dict'])
    return m, c.get('args', {}).get('goal_max', 0)
models = [load(p) for p in sys.argv[2:4]]
print('bucket(steps) | n | copy-current | ' + ' | '.join(f'goal_max={g}: true goal / wrong goal' for _, g in models))
for lo, hi in [(5, 25), (25, 50), (50, 100), (100, 200), (200, 400), (400, 800)]:
    ok = idx[idx + hi <= ee]
    if len(ok) < 100: continue
    t = ok[torch.randint(len(ok), (1500,), device=dev)]; d = torch.randint(lo, hi, (len(t),), device=dev)
    hist = torch.stack([z[torch.maximum(t - 10, start[t])], z[torch.maximum(t - 5, start[t])], z[t]], 1)
    g, gw = z[t + d], z[torch.randint(len(z), (len(t),), device=dev)]
    tgt = z[t + 5]; row = [f'{lo}-{hi}', str(len(t)), f'{(z[t] - tgt).pow(2).sum(-1).median().item():.1f}']
    for m, _ in models:
        with torch.no_grad():
            e = []
            for goal in (g, gw):
                zs = torch.stack([m.sample(hist, goal, steps=16)[:, 0] for _ in range(16)]).mean(0)
                e.append((zs - tgt).pow(2).sum(-1).median().item())
        row.append(f'{e[0]:.1f} / {e[1]:.1f}')
    print(' | '.join(row), flush=True)
