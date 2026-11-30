"""Charts for the project video (16:9 PNGs, 1920x1080). All numbers come from FINAL_REPORT_BRIEF.md.

Usage: python plot_video_figures.py OUTDIR [--episodes-json DIR_WITH_cl_vgate_*.json]
"""
import os, sys, json, glob, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--episodes-json', default=None); ap.add_argument('--seed', type=int, default=None)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

OURS, RAND, BASE, INK, MUTED, GRID = '#2E6FD8', '#D97A1E', '#9AA0A6', '#1F2328', '#59636E', '#E6E8EB'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 22, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'axes.titlesize': 26, 'axes.titlelocation': 'left', 'axes.titlepad': 24})


def fig():
    f, ax = plt.subplots(figsize=(19.2, 10.8), dpi=100)
    ax.grid(axis='y', color=GRID, lw=1); ax.set_axisbelow(True)
    return f, ax


def save(f, name, note):
    f.text(0.01, 0.015, note, fontsize=15, color=MUTED)
    f.tight_layout(rect=(0, 0.04, 1, 1)); f.savefig(os.path.join(a.out, name), facecolor='white'); plt.close(f)


def bars(ax, labels, vals, colors, fmt='{:.1f}%'):
    b = ax.bar(labels, vals, color=colors, width=0.62)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.2, fmt.format(v), ha='center', va='bottom', fontsize=24, color=INK,
                fontweight='bold')
    ax.set_ylim(0, 100); ax.set_ylabel('Success rate (%)')


# 1. Headline: batch Z (pre-registered, 300 new episodes each)
f, ax = fig()
bars(ax, ['Plan at every\ndecision', 'Random gate\n(same planning rate)', 'Score gate\n(ours)'], [28.0, 43.7, 90.3],
     [BASE, RAND, OURS])
for x, it in zip(range(3), [356, 105, 65]):
    ax.text(x, 4, f'{it} CEM iters / episode', ha='center', color='white', fontsize=18, fontweight='bold')
ax.set_title('When to plan: +47 points over random, +62 over planning everywhere')
save(f, '01_headline_batchZ.png', 'Pre-registered batch Z: 300 new episodes per bar (380-439), same seeds across bars. '
     'Single-cube pick-and-place from pixels, 200-step limit.')

# 2. How the system was built (test episodes 0/40/60; last bar is the gate on 320-379)
f, ax = fig()
lab = ['Image policy\nalone', 'Original\nhierarchy', '+ gripper\nfix', '+ 8 waypoint\nsamples', '+ 32\nsamples',
       '+ waypoints on\ngoals within 50', '+ score gate\n(ours)']
val = [14.0, 9.0, 12.7, 34.0, 42.7, 57.3, 90.0]
bars(ax, lab, val, [BASE] * 6 + [OURS]); ax.tick_params(axis='x', labelsize=18)
ax.set_title('Building the system, one change at a time')
save(f, '02_build_ladder.png', 'Each bar adds one change to the bar on its left; 300 paired episodes per bar '
     '(the last bar on episodes 320-379; 90.3% on new episodes 380-439).')

# 3. Success vs compute: score gate vs random gate (batch W) + always / everywhere points
f, ax = fig(); ax.grid(axis='x', color=GRID, lw=1)
sg = [(46, 81.7), (68, 90.0), (97, 89.0)]; rg = [(50, 52.7), (89, 68.7), (111, 84.0)]
ax.plot(*zip(*sg), '-o', color=OURS, lw=3, ms=14, label='Score gate (thresholds 275 / 66 / 6.7)')
ax.plot(*zip(*rg), '-o', color=RAND, lw=3, ms=14, label='Random gate (25% / 50% / 75% planning)')
ax.plot([129], [90.3], 'D', color=INK, ms=14, label='Always plan near / with the cube (earlier controller)')
ax.plot([281], [59.0], 's', color=BASE, ms=16, label='Plan at every decision')
ax.set_xlim(0, 300); ax.set_ylim(40, 100); ax.set_xlabel('CEM iterations per episode (compute)'); ax.set_ylabel('Success rate (%)')
ax.legend(loc='lower right', frameon=False, fontsize=20)
ax.set_title('Same compute, very different results: the gate spends it where it matters')
save(f, '03_success_vs_compute.png', 'Batch W (pre-registered, episodes 320-379, 300 each); plan-everywhere point from '
     'batch Y on the same episodes.')

# 4. Where the gate plans: share of decisions planned, by phase (batch Z)
f, ax = fig()
import numpy as np
ph = ['Free space\n(hand away from cube)', 'Near the cube\n(reach and grasp)', 'Carrying the cube']
x = np.arange(3); w = 0.36
for off, vals, c, l in [(-w / 2, [1, 4, 69], OURS, 'Score gate'), (w / 2, [32, 30, 32], RAND, 'Random gate')]:
    b = ax.bar(x + off, vals, w, color=c, label=l)
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v + 1.2, f'{v}%', ha='center', fontsize=24, fontweight='bold', color=INK)
ax.set_xticks(x, ph); ax.set_ylim(0, 100); ax.set_ylabel('Decisions where CEM runs (%)')
ax.legend(frameon=False, loc='upper left'); ax.set_title('Never told about phases, the gate plans almost only while carrying')
save(f, '04_planning_by_phase.png', 'Batch Z. Both gates plan on about 31% of all decisions; phases are labelled from the '
     'simulator for analysis only.')

# 5. Why: the policy's guess cost by phase, log scale, with the threshold
f, ax = fig()
b = ax.bar(['Free space', 'Near the cube', 'Carrying'], [0.6, 3.9, 218], color=[BASE, BASE, OURS], width=0.6)
for r, v in zip(b, [0.6, 3.9, 218]):
    ax.text(r.get_x() + r.get_width() / 2, v * 1.15, f'{v:g}', ha='center', fontsize=26, fontweight='bold', color=INK)
ax.set_yscale('log'); ax.set_ylim(0.1, 2000); ax.axhline(66.1, color=RAND, lw=3, ls='--')
ax.text(-0.4, 75, 'threshold 66.1: plan above this line', color=RAND, fontsize=20, ha='left', va='bottom', fontweight='bold')
ax.set_ylabel("Guess cost: ||predicted(policy action) - waypoint||²")
ax.set_title("The world model flags when the policy's action will miss the waypoint")
save(f, '05_guess_cost_by_phase.png', 'Median guess cost per decision (batch Y, episodes 320-379). One world-model call '
     'per decision; CEM only runs when the cost is above the threshold.')

# 6. Waypoint goal horizon
f, ax = fig(); ax.grid(axis='x', color=GRID, lw=1)
xs = ["anywhere\n(Eric's model)", '200', '100', '50', '25']; ys = [56.6, 72.0, 82.9, 88.4, 84.7]
ax.plot(range(5), ys, '-o', color=OURS, lw=3, ms=16)
for i, v in enumerate(ys):
    ax.text(i, v + 2.5, f'{v:.1f}%', ha='center', fontsize=24, fontweight='bold', color=INK)
ax.set_xticks(range(5), xs); ax.set_ylim(40, 100); ax.set_xlabel('Waypoint model trained on goals within N steps')
ax.set_ylabel('Success rate (%)'); ax.set_title('Training waypoints on nearby goals is the biggest single gain')
save(f, '06_waypoint_goal_horizon.png', 'Always-plan controller; 300-900 paired episodes per point (test blocks for 200 and '
     '25; all 900 for anywhere, 100 and 50).')

# 7. Gate cost over one episode (from the video renders), if available
if a.episodes_json:
    fs = sorted(glob.glob(os.path.join(a.episodes_json, 'cl_vgate_*.json')))
    eps = [e for p in fs for e in json.load(open(p))['episodes'] if e['success']]
    if eps:
        e = [x for x in eps if x['seed'] == a.seed][0] if a.seed else sorted(eps, key=lambda e: e['seed'])[0]
        log = e['replan_log']; c = [r.get('gate_c0') for r in log]; phs = [r['phase'] for r in log]
        f, ax = fig()
        col = {'free': BASE, 'near': '#6A9F58', 'held': OURS}
        for i, (v, p) in enumerate(zip(c, phs)):
            if v is not None:
                ax.bar(i, v, color=col.get(p, BASE), width=0.8)
        ax.set_yscale('log'); ax.axhline(66.1, color=RAND, lw=3, ls='--')
        ax.text(len(c) - 0.5, 75, 'plan above this line', color=RAND, fontsize=20, ha='right', fontweight='bold')
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=col[k], label=l) for k, l in [('free', 'free space'), ('near', 'near the cube'),
                                                                    ('held', 'carrying')]], frameon=False, loc='upper left')
        ax.set_xlabel('Decision (every 5 simulator steps)'); ax.set_ylabel('Guess cost')
        ax.set_title(f'One episode (task {e["task"]}, seed {e["seed"]}): the gate fires mostly during the carry')
        save(f, '07_gate_cost_one_episode.png', f'Score-gate episode from the video renders; CEM ran on '
             f'{sum(r["iters"] > 0 for r in log)} of {len(log)} decisions.')
print('figures in', a.out)
