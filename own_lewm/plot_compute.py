"""Figures for the compute study: (1) per-phase hop success vs CEM iterations, (2) closed-loop success vs compute.
Usage: python plot_compute.py results/compute/compute_hops_ep20-39.json results/compute/closed_loop_summary.json OUTDIR
"""
import sys, json, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'   # categorical slots 1-3 (validated all-pairs)
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})
hops_path, cl_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)

# ---------------------------------------------------------------- figure 1
R = json.load(open(hops_path)); Ks = R['args']['report_iters']
PH = ['approach', 'grasp', 'lift', 'carry', 'place']
H = [h for h in R['hops'] if h['phase'] in PH]
fig, axes = plt.subplots(1, 5, figsize=(11, 2.6), sharey=True)
for ax, p in zip(axes, PH):
    hs = [h for h in H if h['phase'] == p]
    pol = np.mean([h['res']['policy']['ok'] for h in hs]) * 100
    for name, col, lab in [('mix300/final', BLUE, 'CEM + policy proposals (refit)'),
                           ('bon300/sofar', ORANGE, 'best-of-N, no refit (same rollouts)'),
                           ('cem300/final', AQUA, 'plain CEM')]:
        y = [np.mean([h['res'][f'{name}/{k}']['ok'] for h in hs]) * 100 for k in Ks]
        ax.plot(Ks, y, color=col, lw=2, marker='o', ms=4, label=lab)
    ax.axhline(pol, color=INK2, lw=1, ls='--', label='policy alone')
    ax.set_xscale('log'); ax.set_xticks(Ks); ax.set_xticklabels([str(k) for k in Ks])
    ax.minorticks_off(); ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_title(f'{p} (n={len(hs)})', fontsize=9, color=INK)
    ax.set_xlabel('CEM iterations')
axes[0].set_ylabel('one-block hop success (%)'); axes[0].set_ylim(0, 100)
hnd, lab = axes[0].get_legend_handles_labels()
fig.legend(hnd, lab, loc='lower center', ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))
fig.suptitle('Where planning compute pays off: one-block hop success vs CEM iterations, by phase '
             '(1,301 hops from expert states, calibration episodes 20-39)', fontsize=9.5, color=INK, x=0.01, y=0.99, ha='left')
fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.27, wspace=0.12)
fig.savefig(os.path.join(out, 'fig_phase_compute.png'), dpi=180, bbox_inches='tight')

# ---------------------------------------------------------------- figure 2
C = json.load(open(cl_path))
fig, ax = plt.subplots(figsize=(7.2, 4.2))
fixed = sorted([(v['iters'], v['success'], v['ci'], k) for k, v in C.items() if re.match(r'fixed\d+$', k) and v['n'] >= 200 and v['blocks'] == [0, 40]])
xs = [max(f[0], 0.5) for f in fixed]  # policy alone (0 iters) drawn at 0.5 on the log axis
ax.plot(xs, [f[1] for f in fixed], color=BLUE, lw=2, marker='o', ms=5, label='fixed budget')
ax.vlines(xs, [f[2][0] for f in fixed], [f[2][1] for f in fixed], color=BLUE, lw=1, alpha=0.5)
for x, f in zip(xs, fixed):
    ax.annotate('policy alone' if f[0] == 0 else f'K={int(f[0])}', (x, f[1]), textcoords='offset points',
                xytext=(5, -11), fontsize=7.5, color=INK2)
LABEL = {'stall_sofar': 'early stop (elite cost)', 'dist_1_3_10': 'd_wp gate 1/3/10', 'dist_3_5_20': 'd_wp gate 3/5/20',
         'phase_10_3_1': 'phase gate 10/3/1', 'random_p40': 'random 1|10 (p=.40)', 'random_p11': 'random 1|10 (p=.11)',
         'random_p74': 'random 1|10 (p=.74)', 'lost10': 'K=10, policy when lost *', 'grip10': 'K=10, policy gripper',
         'bon10_sofar': 'best-of-N K=10'}
OFF = {'random_p11': (6, -10), 'phase_10_3_1': (6, 4), 'random_p40': (-30, -26), 'dist_1_3_10': (-70, 6),
       'random_p74': (6, -10), 'bon10_sofar': (6, -10), 'lost10': (6, 4), 'grip10': (6, -13)}
ad = [(v['iters'], v['success'], v['ci'], k) for k, v in C.items() if k in LABEL and v['n'] >= 200]
for it, s, ci, k in ad:
    col = INK2 if k.startswith('random') or k.startswith('bon') else ORANGE
    ax.plot([it], [s], marker='D', ms=6, color=col, ls='none', mec=SURF, mew=1.5)
    ax.vlines([it], [ci[0]], [ci[1]], color=col, lw=1, alpha=0.4)
    ax.annotate(LABEL[k], (it, s), textcoords='offset points', xytext=OFF.get(k, (6, 4)), fontsize=7, color=INK)
ax.plot([], [], marker='D', ms=6, color=INK2, ls='none', label='controls (random allocation, no refit)')
ax.plot([], [], marker='D', ms=6, color=ORANGE, ls='none', label='adaptive rules / variants')
ax.set_xscale('log'); ax.set_xticks([0.5, 1, 3, 10, 30]); ax.set_xticklabels(['0', '1', '3', '10', '30']); ax.minorticks_off()
ax.set_xlabel('mean CEM iterations per replan (log)'); ax.set_ylabel('closed-loop success (%)')
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_ylim(0, 45)
ax.legend(frameon=False, fontsize=8, loc='upper left')
ax.set_title('Closed loop: success vs planning compute (200 held-out episodes each, 95% CI)', fontsize=9.5, color=INK, loc='left')
fig.text(0.01, -0.02, '* lost threshold chosen on these test episodes; on fresh episodes 60-79 it scored 26% vs 25% for fixed K=10 (4.4 iters/replan).',
         fontsize=7, color=INK2, ha='left')
fig.tight_layout()
fig.savefig(os.path.join(out, 'fig_closed_loop_pareto.png'), dpi=180, bbox_inches='tight')
print('wrote', out)
