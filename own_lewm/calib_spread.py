"""Calibrate the flow-sample-spread gate from a calibration run (episodes 20-39 only) and summarise multimodality.
Usage: python calib_spread.py results/compute_cuda/cl_flowgrip10m32cal_ep20-39.json
Prints the spread quantiles, the median threshold, P(spread > threshold | phase), spread for successful vs failed
episodes, and the multimodality diagnostics mm = ||medoid - mean||^2 (relative to spread) and eig1 (top eigenvalue share).
"""
import json, sys
import numpy as np

d = json.load(open(sys.argv[1]))
R = [(r, e['success']) for e in d['episodes'] for r in e['replan_log'] if r.get('spread') is not None]
sp = np.array([r['spread'] for r, _ in R])
thr = float(np.median(sp))
print(f'replans {len(sp)}; spread quantiles 10/25/50/75/90: ' + ' '.join(f'{np.quantile(sp, q):.2f}' for q in (.1, .25, .5, .75, .9)))
print(f'THRESHOLD (median) {thr:.4f}')
for ph in ['free', 'near', 'held']:
    m = np.array([r['phase'] == ph for r, _ in R])
    if m.any():
        print(f'  phase {ph:5s}: n={m.sum():5d}  P(spread > thr) = {np.mean(sp[m] > thr):.2f}  median spread {np.median(sp[m]):.2f}')
s = np.array([ok for _, ok in R])
print(f'  replans in successful episodes: P(high) {np.mean(sp[s] > thr):.2f}; failed: {np.mean(sp[~s] > thr):.2f}')
mm = np.array([r['mm'] for r, _ in R]); e1 = np.array([r['eig1'] for r, _ in R])
rel = mm / np.maximum(sp, 1e-9)
print(f'multimodality: ||medoid-mean||^2 / spread median {np.median(rel):.3f} (90th pct {np.quantile(rel, .9):.3f}); '
      f'top-eigenvalue share median {np.median(e1):.2f} (90th pct {np.quantile(e1, .9):.2f})')
