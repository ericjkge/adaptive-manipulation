"""Figure for the deployable gripper fix: success (95% Wilson CI) and CEM iterations per replan for each source of the
"held" signal, with and without the learned lost fallback, next to the sim-state version and its repeat run.
Usage: python plot_deploy.py results/compute_cuda/compact_cuda.json OUTDIR
"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GREY, ORANGE, BLUE, AQUA = '#8a8984', '#eb6834', '#2a78d6', '#1baf7a'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})
C = json.load(open(sys.argv[1])); out = sys.argv[2]; B = ['0', '40', '60']


def stats(name):
    eps = [e for b in B for e in C[name][b]['episodes']]
    k, n = sum(e[1] for e in eps), len(eps); p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h), sum(e[3] for e in eps) / sum(e[2] for e in eps)


rows = [('fixed10', 'CEM K=10, no gripper fix', GREY),
        ('gripheld10', 'held from sim state (cube height)', GREY),
        ('gripheld10r1', 'same, repeat run (new CEM seed)', GREY),
        ('gripcontact10', 'held from gripper contact sensor', ORANGE),
        ('gripheldlearned10', 'held from learned detector (latent + oracle d_wp)', BLUE),
        ('deploy10', 'contact + learned lost fallback, K=10', ORANGE),
        ('deploy5', 'contact + learned lost fallback, K=5', ORANGE),
        ('deploypix10', 'learned held + learned lost detectors', BLUE)]
rows = [r for r in rows if r[0] in C and all(b in C[r[0]] for b in B)]
fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(rows) + 1.2))
for i, (k, lab, col) in enumerate(rows[::-1]):
    s, lo, hi, it = stats(k)
    ax.barh(i, s, color=col, height=0.62)
    ax.plot([lo, hi], [i, i], color=INK, lw=1)
    ax.text(hi + 1, i, f'{s:.1f}%  ({it:.1f} it/replan)', va='center', fontsize=7.5, color=INK2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows[::-1]])
ax.set_xlim(0, 85); ax.set_xlabel('closed-loop success (%), 300 held-out episodes, 95% CI')
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title('Gripper fix without simulator state', fontsize=9.5, color=INK, loc='left')
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_deploy.png'), dpi=180, bbox_inches='tight')
print('wrote', os.path.join(out, 'fig_deploy.png'))
