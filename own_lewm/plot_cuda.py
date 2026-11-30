"""Figure for the CUDA confirmation runs: success with 95% Wilson CI per controller, and the compute curves with and
without the held-only policy gripper. Usage: python plot_cuda.py results/compute_cuda/compact_cuda.json OUTDIR
"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GREY = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984'
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})
C = json.load(open(sys.argv[1])); out = sys.argv[2]
B = ['0', '40', '60']


def stats(name):
    eps = [e for b in B for e in C[name][b]['episodes']]
    k, n = sum(e[1] for e in eps), len(eps); p = k / n; z = 1.96; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h), sum(e[3] for e in eps) / sum(e[2] for e in eps)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.35, 1]))
rows = [('fixed0', 'Policy alone', GREY), ('fixed10', 'CEM K=10 (baseline)', GREY),
        ('lost10', 'K=10, policy when lost (sim-state test)', BLUE), ('lostlearned10', 'K=10, policy when lost (learned detector)', BLUE),
        ('recover10', 'K=10, oracle recovery waypoints', AQUA), ('gripheld10', 'K=10, policy gripper while held', ORANGE),
        ('gripheldlost10', '+ policy when lost', ORANGE), ('gripheldrec10', '+ oracle recovery waypoints', ORANGE)]
for i, (k, lab, col) in enumerate(rows[::-1]):
    s, lo, hi, it = stats(k)
    ax1.barh(i, s, color=col, height=0.62)
    ax1.plot([lo, hi], [i, i], color=INK, lw=1)
    ax1.text(hi + 1, i, f'{s:.1f}%  ({it:.1f} it/replan)', va='center', fontsize=7.5, color=INK2)
ax1.set_yticks(range(len(rows))); ax1.set_yticklabels([r[1] for r in rows[::-1]])
ax1.set_xlim(0, 85); ax1.set_xlabel('closed-loop success (%), 300 held-out episodes, 95% CI')
ax1.grid(axis='x', color=GRID, lw=0.6); ax1.set_axisbelow(True)
ax1.set_title('CUDA (RTX 4090): what moves success', fontsize=9.5, color=INK, loc='left')

for names, col, lab in [(['fixed0', 'fixed10'], GREY, 'CEM as in the README'),
                        (['fixed0', 'gripheld3', 'gripheld5', 'gripheld10', 'gripheld20'], ORANGE, 'policy gripper while held')]:
    xs, ys, los, his = [], [], [], []
    for k in names:
        s, lo, hi, it = stats(k); xs.append(max(it, 0.5)); ys.append(s); los.append(lo); his.append(hi)
    ax2.plot(xs, ys, color=col, lw=2, marker='o', ms=5, label=lab)
    ax2.vlines(xs, los, his, color=col, lw=1, alpha=0.5)
ax2.set_xscale('log'); ax2.set_xticks([0.5, 3, 5, 10, 20]); ax2.set_xticklabels(['0', '3', '5', '10', '20']); ax2.minorticks_off()
ax2.set_xlabel('CEM iterations per replan (log; 0 = policy alone)'); ax2.set_ylabel('success (%)'); ax2.set_ylim(0, 70)
ax2.grid(axis='y', color=GRID, lw=0.6); ax2.legend(frameon=False, fontsize=8, loc='upper left')
ax2.set_title('Compute still plateaus at about 10 iterations', fontsize=9.5, color=INK, loc='left')
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig_cuda_results.png'), dpi=180, bbox_inches='tight')
print('wrote', os.path.join(out, 'fig_cuda_results.png'))
