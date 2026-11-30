"""Summarise closed_loop_budget.py results: success (Wilson 95% CI), compute per replan, paired exact McNemar tests.

Pools every result file cl_<name>_ep<a>-<b>.json found for a config (e.g. the two test blocks ep0-19 and ep40-59).
Compute is reported per replan (mean CEM iterations per planning call), NOT per episode: episodes that succeed stop
early, so per-episode compute would make better controllers look cheaper for free.
Usage: python analyze_closed_loop.py [--dir results/compute] [--ref fixed10] [--blocks 0 40]
"""
import glob, json, os, re, argparse
from collections import defaultdict
import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser()
ap.add_argument('--dir', default='results/compute')
ap.add_argument('--ref', default='fixed10')
ap.add_argument('--blocks', type=int, nargs='+', default=[0, 40])
ap.add_argument('--out', default=None)
a = ap.parse_args()

runs = defaultdict(dict)
for f in glob.glob(os.path.join(a.dir, 'cl_*_ep*-*.json')):
    m = re.match(r'cl_(.+)_ep(\d+)-(\d+)\.json', os.path.basename(f))
    if int(m.group(2)) in a.blocks:
        runs[m.group(1)][int(m.group(2))] = json.load(open(f))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


rows = {}
for name, blocks in runs.items():
    eps = {e['seed']: e for b in sorted(blocks) for e in blocks[b]['episodes']}
    reps = [r for e in eps.values() for r in e['replan_log']]
    succ = np.array([e['success'] for e in eps.values()])
    by_ph = {p: np.mean([r['iters'] for r in reps if r['phase'] == p] or [np.nan]) for p in ('free', 'near', 'held')}
    share = {p: np.mean([r['phase'] == p for r in reps]) for p in ('free', 'near', 'held')}
    fp = defaultdict(int)
    for e in eps.values():
        fp[e['phase']] += 1
    rows[name] = dict(n=len(eps), blocks=sorted(blocks), success=100 * succ.mean(), ci=wilson(succ.sum(), len(eps)),
                      iters=float(np.mean([r['iters'] for r in reps])), by_phase=by_ph, share=share,
                      furthest=dict(fp), eps={s: e['success'] for s, e in eps.items()},
                      sec_per_replan=float(np.mean([r['sec'] for r in reps])))


def order(n):
    m = re.match(r'fixed(\d+)$', n)
    return (0, int(m.group(1))) if m else (1, n)


ref = rows.get(a.ref)
print(f'{"config":16s} {"n":>4s} {"blocks":>8s} {"success":>8s} {"95% CI":>13s} {"iters/replan":>12s} '
      f'{"iters free/near/held":>22s} {"vs " + a.ref + " (paired)":>26s}  furthest phase (approach/grasp/lift/carry/place/success)')
for name in sorted(rows, key=order):
    r = rows[name]
    cmp_ = ''
    if ref is not None and name != a.ref:
        common = sorted(set(r['eps']) & set(ref['eps']))
        x = np.array([r['eps'][s] for s in common]); y = np.array([ref['eps'][s] for s in common])
        b, c = int((x & ~y).sum()), int((~x & y).sum())
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        cmp_ = f'{(x.mean()-y.mean())*100:+5.1f} ({b}/{c}, p={p:.3f}, n={len(common)})'
    fp = r['furthest']
    print(f'{name:16s} {r["n"]:4d} {str(r["blocks"]):>8s} {r["success"]:7.1f}% [{r["ci"][0]:4.1f},{r["ci"][1]:5.1f}] '
          f'{r["iters"]:12.2f} {r["by_phase"]["free"]:7.1f}/{r["by_phase"]["near"]:5.1f}/{r["by_phase"]["held"]:5.1f}   '
          f'{cmp_:>26s}  {"/".join(str(fp.get(p, 0)) for p in ["approach", "grasp", "lift", "carry", "place", "success"])}')
if a.out:
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'eps'} for k, v in rows.items()}, open(a.out, 'w'), indent=1)
