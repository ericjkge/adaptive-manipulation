"""Figure for learned (flow) waypoints: success (95% Wilson CI) and CEM iterations per replan for each flow-waypoint
controller, next to the policy alone and the oracle-waypoint references. Usage:
python plot_flow.py results/compute_cuda/compact_cuda.json OUTDIR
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


rows = [('fixed0', 'policy alone (no planning)', GREY),
        ('flow10', 'learned waypoints, 1 sample, plain CEM', ORANGE),
        ('flowgrip10', '+ gripper fix (held from sim state)', ORANGE),
        ('flowgripC10', '+ gripper fix (held from contact sensor)', ORANGE),
        ('flowgrip3m8', '8 samples averaged, gripper fix, K=3', ORANGE),
        ('flowgrip10m8', '8 samples averaged, gripper fix, K=10', ORANGE),
        ('flowgrip10m8r1', 'same, repeat run (new CEM seed)', ORANGE),
        ('flowgrip10m32', '32 samples averaged, gripper fix, K=10', ORANGE),
        ('flowpix10m8', '8 samples, learned held detector', BLUE),
        ('flowpixlost10m8', '8 samples, learned held + lost (no sim state, no expert)', BLUE),
        ('gripheld10', 'reference: expert waypoints + gripper fix', GREY),
        ('deploypix10', 'reference: expert waypoints + learned detectors', GREY)]
rows = [r for r in rows if r[0] in C and all(b in C[r[0]] for b in B)]
fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(rows) + 1.2))
for i, (k, lab, col) in enumerate(rows[::-1]):
    s, lo, hi, it = stats(k)
    ax.barh(i, s, color=col, height=0.62)
    ax.plot([lo, hi], [i, i], color=INK, lw=1)
    ax.text(hi + 1, i, f'{s:.1f}%  ({it:.1f} it/replan)', va='center', fontsize=7.5, color=INK2)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows[::-1]])
ax.set_xlim(0, 85); ax.set_xlabel('closed-loop success (%), 300 held-out episodes, 95% CI')
ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title('Learned (flow) waypoints in the full hierarchy', fontsize=9.5, color=INK, loc='left')
fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_flow.png'), dpi=180, bbox_inches='tight')
print('wrote', os.path.join(out, 'fig_flow.png'))

# ---- second figure: 32-sample controllers and compute gates (test blocks), and the fresh held-out episodes ----
from matplotlib.patches import Patch


def stats_b(name, blocks):
    global B
    old, B = B, blocks
    try: return stats(name)
    finally: B = old


panels = [('test episodes (blocks 0, 40, 60)', ['0', '40', '60'], [
    ('flowgrip10m32', 'fixed K=10 (sim held)', ORANGE),
    ('flowgrip10m32r1', 'fixed K=10, repeat run', ORANGE),
    ('flowgrip3m32', 'fixed K=3 (sim held)', ORANGE),
    ('flowgrip10m32rand', 'random K=10/3, matched compute', ORANGE),
    ('flowgrip10m32spreadinv', 'inverted spread gate', ORANGE),
    ('flowgrip10m32phase', 'privileged phase gate', ORANGE),
    ('flowgrip10m32spread', 'spread gate: K=10 when samples disagree', ORANGE),
    ('flowpix10m32', 'learned held, fixed K=10', BLUE),
    ('flowpixfree10m32', 'learned held + policy in free space', BLUE)]),
          ('fresh held-out episodes (blocks 80, 100, 120)', ['80', '100', '120'], [
    ('fixed0', 'policy alone (no planning)', GREY),
    ('gripheld10', 'expert waypoints + sim held, K=10', GREY),
    ('flowgrip10m32spread', 'spread gate (sim held)', ORANGE),
    ('flowpix10m32', 'learned held, fixed K=10', BLUE),
    ('flowpixfree10m32', 'learned held + policy in free space', BLUE)])]
panels = [(t, bl, [r for r in rs if r[0] in C and all(b in C[r[0]] for b in bl)]) for t, bl, rs in panels]
hs = [len(rs) for _, _, rs in panels]
fig, axs = plt.subplots(2, 1, figsize=(8.5, 0.42 * sum(hs) + 2.4), gridspec_kw={'height_ratios': hs})
for ax, (title, bl, rs) in zip(axs, panels):
    for i, (k, lab, col) in enumerate(rs[::-1]):
        s, lo, hi, it = stats_b(k, bl)
        ax.barh(i, s, color=col, height=0.62)
        ax.plot([lo, hi], [i, i], color=INK, lw=1)
        ax.text(hi + 1, i, f'{s:.1f}%  ({it:.1f} it/replan)', va='center', fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(rs))); ax.set_yticklabels([r[1] for r in rs[::-1]])
    ax.set_xlim(0, 85); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(title, fontsize=9, color=INK, loc='left')
axs[-1].set_xlabel('closed-loop success (%), 300 episodes each, 95% CI\n(orange and blue rows: 32 averaged flow samples; grey rows: no flow model)')
fig.suptitle('Where to spend planning with learned waypoints', fontsize=9.5, color=INK, x=0.01, ha='left', y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.legend(handles=[Patch(color=GREY, label='reference'), Patch(color=ORANGE, label='learned waypoints, sim-state held'),
                    Patch(color=BLUE, label='fully deployable: learned waypoints + learned detectors')],
           loc='upper left', bbox_to_anchor=(0.01, 0.97), ncol=3, fontsize=7, frameon=False); fig.savefig(os.path.join(out, 'fig_flow_gates.png'), dpi=180, bbox_inches='tight')
print('wrote', os.path.join(out, 'fig_flow_gates.png'))

# ---- third figure: the waypoint flow retrained with near-future goals (Update 5), test and fresh blocks ----
AQ = AQUA
panels = [(t, bl, [r for r in [
    ('fixed0', 'policy alone (no planning)', GREY),
    ('gripheldfree10', 'expert waypoints + sim held + hand-off', GREY),
    ('flowpixfree10m32', "Eric's flow checkpoint", BLUE),
    ('flowg0pixfree10m32', 'same script, goal anywhere ahead (control)', BLUE),
    ('flowg200pixfree10m32', 'goals within 200 steps', AQ),
    ('flowg100pixfree10m32', 'goals within 100 steps', AQ),
    ('flowg100s1pixfree10m32', 'goals within 100, 2nd training seed', AQ),
    ('flowg50pixfree10m32', 'goals within 50 steps', AQ),
    ('flowg25pixfree10m32', 'goals within 25 steps', AQ),
    ('flowg100pixfreeFGm32', "goals within 100, waypoint model given another task's goal", ORANGE)]
    if r[0] in C and all(b in C[r[0]] for b in bl)]) for t, bl in
    [('test episodes (0-19, 40-79)', ['0', '40', '60']), ('fresh episodes (80-139)', ['80', '100', '120']),
     ('untouched episodes (140-199): pre-registered check', ['140', '160', '180'])]]
panels = [p for p in panels if p[2]]
if panels:
    hs = [len(rs) for _, _, rs in panels]
    fig, axs = plt.subplots(len(panels), 1, figsize=(8.5, 0.42 * sum(hs) + 2.4), gridspec_kw={'height_ratios': hs}, squeeze=False)
    for ax, (title, bl, rs) in zip(axs[:, 0], panels):
        for i, (k, lab, col) in enumerate(rs[::-1]):
            s, lo, hi, it = stats_b(k, bl)
            ax.barh(i, s, color=col, height=0.62)
            ax.plot([lo, hi], [i, i], color=INK, lw=1)
            ax.text(hi + 1, i, f'{s:.1f}%  ({it:.1f} it/replan)', va='center', fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(rs))); ax.set_yticklabels([r[1] for r in rs[::-1]])
        ax.set_xlim(0, 105); ax.grid(axis='x', color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=9, color=INK, loc='left')
    axs[-1, 0].set_xlabel('closed-loop success (%), 300 episodes each, 95% CI\n(flow rows: learned held + free-space hand-off,\n32 averaged samples, K=10 near/held, one CEM seed each)')
    fig.suptitle('Goal-conditioned waypoints: retraining the flow with near-future goals', fontsize=9.5, color=INK, x=0.01, ha='left', y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles=[Patch(color=GREY, label='reference'), Patch(color=BLUE, label="goal anywhere ahead (Eric's setting)"),
                        Patch(color=AQ, label='retrained (--goal-max)'), Patch(color=ORANGE, label='goal ablation')],
               loc='upper left', bbox_to_anchor=(0.01, 0.97), ncol=4, fontsize=7, frameon=False)
    fig.savefig(os.path.join(out, 'fig_goalmax.png'), dpi=180, bbox_inches='tight')
    print('wrote', os.path.join(out, 'fig_goalmax.png'))
