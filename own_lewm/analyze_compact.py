"""Summarise an export_compact.py file: success (Wilson 95% CI), iters/replan, furthest phase, paired exact McNemar.
Usage: python analyze_compact.py compact.json [--ref fixed10] [--blocks 0 40 60]
"""
import argparse, json
from collections import Counter
import numpy as np
from scipy.stats import binomtest

ap = argparse.ArgumentParser(); ap.add_argument('path'); ap.add_argument('--ref', default='fixed10')
ap.add_argument('--blocks', nargs='+', default=['0', '40', '60']); a = ap.parse_args()
C = json.load(open(a.path))


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


rows = {}
for name, blocks in C.items():
    eps = [e for b in a.blocks if b in blocks for e in blocks[b]['episodes']]
    if not eps:
        continue
    succ = {e[0]: bool(e[1]) for e in eps}
    rows[name] = dict(n=len(eps), blocks=[b for b in a.blocks if b in blocks], succ=succ,
                      success=100 * np.mean(list(succ.values())), ci=wilson(sum(succ.values()), len(eps)),
                      iters=sum(e[3] for e in eps) / sum(e[2] for e in eps),
                      phase=Counter(e[4] for e in eps), recov=sum(e[5] for e in eps),
                      recov_eps=sum(e[5] > 0 for e in eps), recov_succ=sum(e[5] > 0 and e[1] for e in eps),
                      held_err=(sum(e[8] for e in eps) / max(1, sum(e[2] - e[7] for e in eps)),
                                sum(e[9] for e in eps) / max(1, sum(e[7] for e in eps)))
                      if all(len(e) > 9 and e[8] is not None for e in eps) else None,
                      d_or={p: float(np.median([e[10][p] for e in eps if e[10] and p in e[10]]))
                            for p in ['free', 'near', 'held'] if any(e[10] and p in e[10] for e in eps)}
                      if all(len(e) > 10 for e in eps) and any(e[10] for e in eps) else None)
ref = rows.get(a.ref)
print(f'{"config":16s} {"n":>4s} {"success":>8s} {"95% CI":>13s} {"it/rep":>7s}  {"vs " + a.ref:>24s}  '
      f'approach/grasp/lift/carry/place/success   recoveries (eps, of which succeeded)')
for name in sorted(rows):
    r = rows[name]; cmp_ = ''
    if ref and name != a.ref:
        com = sorted(set(r['succ']) & set(ref['succ']))
        w = sum(r['succ'][s] and not ref['succ'][s] for s in com); l = sum(ref['succ'][s] and not r['succ'][s] for s in com)
        p = binomtest(w, w + l, .5).pvalue if w + l else 1.0
        cmp_ = f'{w:3d} vs {l:3d}, p={p:.3f} (n={len(com)})'
    ph = '/'.join(str(r['phase'].get(k, 0)) for k in ['approach', 'grasp', 'lift', 'carry', 'place', 'success'])
    print(f'{name:16s} {r["n"]:4d} {r["success"]:7.1f}% [{r["ci"][0]:4.1f},{r["ci"][1]:5.1f}] {r["iters"]:7.2f}  {cmp_:>24s}  '
          f'{ph:38s} {r["recov"]} ({r["recov_eps"]}, {r["recov_succ"]})  blocks {r["blocks"]}'
          + (f'  held signal: false {100 * r["held_err"][0]:.1f}% of non-held replans, missed {100 * r["held_err"][1]:.1f}% of held'
             if r['held_err'] else '')
          + ('  waypoint error |z_flow - z_oracle|^2 median by phase: ' + ', '.join(f'{p} {v:.0f}' for p, v in r['d_or'].items())
             if r['d_or'] else ''))
