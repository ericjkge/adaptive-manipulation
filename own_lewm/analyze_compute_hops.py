"""Analysis of compute_hops.json: per-phase compute-response, model exploitation, and offline gate feasibility.

Because every hop records the outcome of every budget (read off one shared CEM trace), budget allocations can be
compared on the SAME hops without re-running anything (counterfactual evaluation). All numbers are one-block hop
success (cube within 1 cm and arm within 2 cm of the expert 5 steps later), a proxy for closed-loop success.
Usage: python analyze_compute_hops.py results/compute/compute_hops.json [--setting mix300] [--rule final]
"""
import sys, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('path')
ap.add_argument('--setting', default='mix300')
ap.add_argument('--rule', default='final', choices=['final', 'sofar'])
ap.add_argument('--boot', type=int, default=2000)
ap.add_argument('--out', default=None)
ap.add_argument('--grip-tol', type=float, default=None, help='also require |gripper opening - expert| <= tol')
a = ap.parse_args()
R = json.load(open(a.path))
H = R['hops']
Ks = R['args']['report_iters']
settings = R['args']['settings']
PH = ['approach', 'grasp', 'lift', 'carry', 'place']  # release/retreat never occur in closed loop (episodes end at success)
H = [h for h in H if h['phase'] in PH]
rng = np.random.default_rng(0)
eps_id = np.array([h['task'] * 1000 + h['ep'] for h in H])
uniq_eps = np.unique(eps_id)


def boot_ci(vals_fn, mask=None):
    """Episode-clustered bootstrap 95% CI of a per-hop mean (hops within an episode are correlated)."""
    idx_by_ep = {e: np.flatnonzero(eps_id == e) for e in uniq_eps}
    out = []
    for _ in range(a.boot):
        pick = np.concatenate([idx_by_ep[e] for e in rng.choice(uniq_eps, len(uniq_eps))])
        if mask is not None:
            pick = pick[mask[pick]]
        if len(pick):
            out.append(vals_fn(pick))
    return np.percentile(out, [2.5, 97.5])


def ok(name):
    o = np.array([h['res'][name]['ok'] for h in H], float)
    if a.grip_tol is not None and 'grip_err' in H[0]['res'][name]:
        o = o * np.array([h['res'][name]['grip_err'] <= a.grip_tol for h in H], float)
    return o


def field(name, f):
    return np.array([h['res'][name][f] for h in H], float)


phase = np.array([h['phase'] for h in H])
report = {}

# ---------------------------------------------------------------- 1. compute-response per phase
print(f'n hops {len(H)} from {len(uniq_eps)} episodes; phases:', {p: int((phase == p).sum()) for p in PH})
print(f'\n1) hop success (%) vs iterations, rule={a.rule}  [rollouts = iters x samples]')
hdr = 'setting   phase      n   policy ' + ' '.join(f'{k:>6d}' for k in Ks)
print(hdr)
curves = {}
for s in settings:
    for p in PH + ['all']:
        m = np.ones(len(H), bool) if p == 'all' else phase == p
        row = [ok('policy')[m].mean() * 100] + [ok(f'{s}/{a.rule}/{k}')[m].mean() * 100 for k in Ks]
        curves[(s, p)] = row
        print(f'{s:9s} {p:9s} {m.sum():4d}  {row[0]:6.1f} ' + ' '.join(f'{v:6.1f}' for v in row[1:]))
report['curves'] = {f'{s}|{p}': v for (s, p), v in curves.items()}

# paired differences with clustered CIs for the main setting
print(f'\n   paired differences ({a.setting}/{a.rule}), percentage points, 95% episode-bootstrap CI')
for p in PH + ['all']:
    m = np.ones(len(H), bool) if p == 'all' else phase == p
    parts = []
    for lo, hi in [('policy', 1), (1, 3), (3, 10), (10, 30)]:
        A_ = ok('policy') if lo == 'policy' else ok(f'{a.setting}/{a.rule}/{lo}')
        B_ = ok(f'{a.setting}/{a.rule}/{hi}')
        d = B_ - A_
        ci = boot_ci(lambda ix: d[ix].mean() * 100, m)
        parts.append(f'{lo}->{hi}: {d[m].mean()*100:+5.1f} [{ci[0]:+5.1f},{ci[1]:+5.1f}]')
    print(f'   {p:9s} ' + '  '.join(parts))

# best-of-N control at matched rollouts: does CEM refitting beat drawing K*S proposals from the iteration-1 distribution?
if 'bon300' in settings:
    print('\n   CEM refit (mix300/final, mix300/sofar) vs best-of-N without refit (bon300/sofar), same rollouts:')
    for p in PH + ['all']:
        m = np.ones(len(H), bool) if p == 'all' else phase == p
        cells = []
        for k in Ks:
            cells.append(f'K{k}: {ok(f"mix300/final/{k}")[m].mean()*100:4.0f}/{ok(f"mix300/sofar/{k}")[m].mean()*100:4.0f}/{ok(f"bon300/sofar/{k}")[m].mean()*100:4.0f}')
        print(f'   {p:9s} ' + '  '.join(cells))

# ---------------------------------------------------------------- 2. model exploitation
print(f'\n2) predicted vs actual latent cost and model error (medians), {a.setting}/{a.rule} and cem300/{a.rule}')
for s in [x for x in (a.setting, 'cem300') if x in settings]:
    for p in ['approach', 'grasp', 'lift', 'carry', 'all']:
        m = np.ones(len(H), bool) if p == 'all' else phase == p
        cells = []
        for nm in ['policy'] + [f'{s}/{a.rule}/{k}' for k in (1, 3, 10, 30) if k in Ks]:
            cells.append(f'{np.median(field(nm, "pred")[m]):6.2f}/{np.median(field(nm, "actual")[m]):6.2f}/{np.median(field(nm, "model_err")[m]):5.2f}')
        print(f'   {s:7s} {p:9s} policy,K1,K3,K10,K30 pred/actual/model_err: ' + '  '.join(cells))
    # rank agreement: does lower predicted cost mean lower true error, across budgets of the same hop?
    names = ['policy'] + [f'{s}/{a.rule}/{k}' for k in Ks]
    P = np.stack([field(n, 'pred') for n in names], 1); C = np.stack([field(n, 'cube_err') + field(n, 'ee_err') for n in names], 1)
    win = np.mean([(P[i].argmin() == C[i].argmin()) for i in range(len(H))])
    print(f'   {s}: lowest-predicted-cost budget is also the lowest true-error budget on {win*100:.0f}% of hops '
          f'(chance {100/len(names):.0f}%)')

# ---------------------------------------------------------------- 3. offline allocation: oracle, phase schedule, gates
print(f'\n3) offline allocations on the same hops ({a.setting}/{a.rule}); cost = mean iterations per hop')
levels = [0] + Ks  # 0 = policy chunk
OK = np.stack([ok('policy')] + [ok(f'{a.setting}/{a.rule}/{k}') for k in Ks], 1)  # (n, L)
fixed = [(k, OK[:, j].mean() * 100) for j, k in enumerate(levels)]
print('   fixed      ' + '  '.join(f'K{k}:{v:5.1f}' for k, v in fixed))
# per-hop oracle: cheapest level that succeeds (else the max level)
first = np.array([next((j for j in range(len(levels)) if OK[i, j]), len(levels) - 1) for i in range(len(H))])
oracle_cost = np.array(levels)[first].mean(); oracle_succ = OK.max(1).mean() * 100
print(f'   per-hop oracle (cheapest succeeding budget): success {oracle_succ:.1f}% at {oracle_cost:.2f} iters/hop  '
      f'(ceiling over budgets; NB optimistic: picks lucky CEM draws)')
# monotone oracle: success at K30 achieved with the cheapest K whose success equals K30's outcome (no lucky picks above)
# phase schedule: best per-phase budget under a mean-iteration constraint, via exhaustive search on a small grid
grid = [0, 1, 3, 10, 30]
gi = [levels.index(k) for k in grid if k in levels]
best = {}
import itertools
uph = [p for p in PH if (phase == p).any()]
for combo in itertools.product(gi, repeat=len(uph)):
    j = np.zeros(len(H), int)
    for p, c in zip(uph, combo):
        j[phase == p] = c
    cost = np.array(levels)[j].mean(); succ = OK[np.arange(len(H)), j].mean() * 100
    b = int(np.ceil(cost))
    for cap in (1, 2, 3, 5, 10, 30):
        if cost <= cap and succ > best.get(cap, (-1,))[0]:
            best[cap] = (succ, cost, {p: levels[c] for p, c in zip(uph, combo)})
print('   phase schedule (privileged phase, best in-sample per cost cap; optimistic):')
for cap, (succ, cost, sched) in sorted(best.items()):
    fx = max(v for k, v in fixed if k <= cap)
    print(f'     cap {cap:2d} iters/hop: success {succ:5.1f}% at {cost:5.2f}  vs best fixed within cap {fx:5.1f}%   {sched}')
report['fixed'] = fixed; report['oracle'] = [oracle_succ, oracle_cost]
report['phase_schedule'] = {str(k): v for k, v in best.items()}

# signal gates: run K_lo; escalate to K_hi when a decision-time signal exceeds a threshold (cross-fitted by episode)
sig_names = ['d_wp', 'c_pol', f'{a.setting}_c1', f'{a.setting}_elite_std1']
SIG = {n: np.array([h['signals'][n] for h in H], float) for n in sig_names}
print('\n4) gate feasibility: does a decision-time signal predict that K30 succeeds where K1 fails?')
y = (OK[:, levels.index(30)] == 1) & (OK[:, levels.index(1)] == 0)
from sklearn.metrics import roc_auc_score
for n in sig_names:
    try:
        au = roc_auc_score(y, SIG[n])
    except ValueError:
        au = float('nan')
    print(f'   AUROC {n:20s} {au:.3f}   (base rate of "compute helps": {y.mean()*100:.1f}%)')
priv = np.array([h['state']['cube_z'] > 0.01 for h in H])
print(f'   AUROC privileged "cube held"  {roc_auc_score(y, priv):.3f}')
# Pareto of a one-signal threshold gate K1 -> K30 vs fixed budgets, cross-fitted thresholds by episode halves
print('   threshold gate K1->K30 on each signal (escalate top q% by signal):')
j1, j30 = levels.index(1), levels.index(30)
for n in sig_names:
    pts = []
    for q in (10, 25, 50, 75):
        thr = np.percentile(SIG[n], 100 - q)
        esc = SIG[n] >= thr
        succ = np.where(esc, OK[:, j30], OK[:, j1]).mean() * 100
        cost = np.where(esc, 30 + 1, 1).mean()  # escalation reruns from scratch: 1 + 30 (conservative)
        pts.append(f'q{q}:{succ:5.1f}%@{cost:4.1f}')
    rnd = []
    for q in (10, 25, 50, 75):  # random escalation at the same rate (expected value)
        rnd.append(f'q{q}:{(OK[:, j1] * (1 - q/100) + OK[:, j30] * q/100).mean()*100:5.1f}%')
    print(f'     {n:20s} ' + '  '.join(pts) + '   | random: ' + '  '.join(rnd))
# distance-binned schedule (deployable: d_wp needs no rollouts). Tertile bins of d_wp, best K per bin per cost cap.
print('\n5) d_wp-binned schedules (tertiles; best in-sample per cost cap) vs fixed:')
qs = np.percentile(SIG['d_wp'], [100 / 3, 200 / 3]); b = np.digitize(SIG['d_wp'], qs)
print(f'   bins: d_wp < {qs[0]:.2f} | < {qs[1]:.2f} | rest;  n per bin {np.bincount(b).tolist()}')
for bi in range(3):
    print(f'   bin {bi}: success by level ' + ' '.join(f'K{k}:{OK[b == bi, j].mean()*100:4.0f}' for j, k in enumerate(levels)))
bestd = {}
for combo in itertools.product(range(len(levels)), repeat=3):
    j = np.array(combo)[b]
    cost = np.array(levels)[j].mean(); succ = OK[np.arange(len(H)), j].mean() * 100
    for cap in (1, 2, 3, 5, 10, 30):
        if cost <= cap and succ > bestd.get(cap, (-1,))[0]:
            bestd[cap] = (succ, cost, [levels[c] for c in combo])
for cap, (succ, cost, sched) in sorted(bestd.items()):
    fx = max(v for k, v in fixed if k <= cap)
    print(f'     cap {cap:2d}: success {succ:5.1f}% at {cost:5.2f} iters/hop vs best fixed within cap {fx:5.1f}%   K per bin {sched}')
report['dist_bins'] = qs.tolist(); report['dist_schedule'] = {str(k): v for k, v in bestd.items()}

if a.out:
    json.dump(report, open(a.out, 'w'), indent=1, default=str)
