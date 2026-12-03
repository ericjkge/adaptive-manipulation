"""Paper figures for the final report (PDF + 300-dpi PNG, sized for a 7-inch two-column page).

Usage (from own_lewm/):  python plot_report_figures.py ../report_figures
Needs numpy, matplotlib, imageio, imageio-ffmpeg. Reads ../report_data/*.csv (make_report_data.py), the batch Z2
per-decision logs (results/compute_cuda/raw_z2/) and the episode renders in ../video_assets/episodes/.
Every number comes from those files; nothing is typed in by hand except the batch W gate thresholds (labels only).
"""
import csv, glob, gzip, json, os, sys
from collections import Counter, defaultdict
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = sys.argv[1] if len(sys.argv) > 1 else '../report_figures'
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
P = lambda *p: os.path.join(ROOT, *p)

# Muted slate / sand palette (checked for protan, deutan and tritan separation). Identity follows the controller, never
# its rank. DARK[c] is the matching edge and text colour (the light fills are too pale for text on white).
OURS, RAND, BASE, ORACLE, ERIC = '#366380', '#E4B878', '#BDBDBD', '#B8643F', '#86ACCF'
DARK = {OURS: '#24455A', RAND: '#925E2D', BASE: '#7A7A7A', ORACLE: '#7F4329', ERIC: '#4F7FA8'}
INK, MUTED, GRID = '#1F2328', '#59636E', '#E6E8EB'
PH = {'free': '#CFCFCF', 'near': '#7FA27A', 'held': '#8E5F86'}
PHL = {'free': 'free space', 'near': 'near the cube', 'held': 'carrying'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                     'legend.fontsize': 7.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
                     'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.dpi': 300})


def save(f, name):
    f.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight', facecolor='white')
    f.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', facecolor='white'); plt.close(f); print(name)


def grid(ax, axis='x'):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


# ---- data ----------------------------------------------------------------------------------------------------------
EP = defaultdict(dict)  # (config) -> {seed: row} for single-cube CUDA runs, per block group
for r in csv.DictReader(open(P('report_data/episodes.csv'))):
    if r['source'] == 'cuda_single':
        EP[(r['config'], r['block'])][int(r['seed'])] = r
Z, W, T, F, U = ['380', '400', '420'], ['320', '340', '360'], ['0', '40', '60'], ['80', '100', '120'], ['140', '160', '180']


def eps(cfg, blocks):
    return [e for b in blocks for e in EP[(cfg, b)].values()]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * p, 100 * (c - h), 100 * (c + h)


def stat(cfg, blocks):
    e = eps(cfg, blocks); k = sum(int(x['success']) for x in e)
    s, lo, hi = wilson(k, len(e))
    return dict(s=s, lo=lo, hi=hi, n=len(e), it=np.mean([float(x['cem_iters']) for x in e]))


RAW = {}
for f in glob.glob(os.path.join(HERE, 'results/compute_cuda/raw_z2/cl_*.json.gz')):
    cfg = os.path.basename(f)[3:].split('_ep')[0]
    RAW.setdefault(cfg, []).extend(json.load(gzip.open(f))['episodes'])

# Controllers on the headline episodes 380-439 (batches Z and Z2), in a fixed order and colour.
CTRL = [('z2policy', 'Image policy alone', BASE, ''),
        ('z2ericplanall', "Plan every step, original waypoints", BASE, '//'),
        ('zplanall', 'Plan every step', BASE, ''),
        ('zrand', 'Random gate, seed 0', RAND, ''),
        ('z2rand_s1', 'Random gate, seed 1', RAND, ''),
        ('z2ericgate', 'Score gate, original waypoints', OURS, '//'),
        ('z2nearheld', 'Oracle: plan near cube or carrying', ORACLE, ''),
        ('z2held', 'Oracle: plan only while carrying', ORACLE, ''),
        ('zgate', 'Score gate (ours), seed 0', OURS, ''),
        ('z2gate_s1', 'Score gate (ours), seed 1', OURS, '')]
ST = {c: stat(c, Z) for c, *_ in CTRL}
# The main figures show one CEM seed (seed 0, the pre-registered one) and the five controllers that answer the main
# questions; the second seed and the original-waypoint rows appear in Fig 7 (2x2) and Fig 10 (paired effects).
MAIN = [('z2policy', 'Image policy alone', BASE, ''),
        ('zplanall', 'Plan every step', BASE, ''),
        ('zrand', 'Random gate (same planning rate)', RAND, ''),
        ('z2held', 'Oracle*: plan only while carrying', ORACLE, ''),
        ('zgate', 'Score gate (ours)', OURS, '')]
FOOT = '* privileged baseline: reads the phase from the simulator, which the score gate never sees'

# ---- Fig 1: main results with CIs ------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(7, 2.1))
y = np.arange(len(MAIN))
for i, (c, lab, col, hat) in enumerate(MAIN):
    s = ST[c]
    ax.barh(i, s['s'], color=col if not hat else 'white', edgecolor=DARK[col], hatch=hat, lw=0.8, height=0.68)
    ax.errorbar(s['s'], i, xerr=[[s['s'] - s['lo']], [s['hi'] - s['s']]], color=INK, lw=0.8, capsize=2)
    ax.text(s['hi'] + 1.2, i, f"{s['s']:.1f}%", va='center', fontsize=7.5, color=INK, fontweight='bold')
    ax.text(1.09, i, f"{s['it']:.0f}", va='center', ha='right', fontsize=7.5, color=MUTED, transform=ax.get_yaxis_transform())
ax.text(1.09, 1.0, 'CEM iters\n/ episode', ha='right', va='bottom', fontsize=7, color=MUTED, transform=ax.transAxes)
ax.set_yticks(y, [l for _, l, *_ in MAIN]); ax.set_xlim(0, 100); ax.set_xlabel('Success rate (%), 95% Wilson CI')
grid(ax); ax.set_title('Success on 300 paired episodes per controller (episodes 380–439)')
ax.text(0, -0.34, FOOT, transform=ax.transAxes, fontsize=6.5, color=MUTED)
save(f, 'fig01_main_results')

# ---- Fig 2: success vs compute ---------------------------------------------------------------------------------------
f, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.9), gridspec_kw=dict(width_ratios=[1.15, 1]))
for c, lab, col, hat in MAIN + [('z2nearheld', '', ORACLE, '')]:
    s = ST[c]
    a1.errorbar(s['it'], s['s'], yerr=[[s['s'] - s['lo']], [s['hi'] - s['s']]], fmt='o' if not hat else 's',
                color=col, mfc=col if not hat else 'white', mec=DARK[col], ms=5, lw=0.8, capsize=1.5)
for c, txt, dx, dy, ha in [('zgate', 'score gate (ours)', 2, -9, 'center'), ('z2held', 'oracle*: carrying only', 14, 0, 'left'),
                           ('z2nearheld', 'oracle*: near cube\nor carrying', 12, -8, 'left'), ('zrand', 'random gate', 12, 0, 'left'),
                           ('zplanall', 'plan every step', -12, 0, 'right'), ('z2policy', 'policy alone', 12, 0, 'left')]:
    s = ST[c]; a1.annotate(txt, (s['it'], s['s']), (s['it'] + dx, s['s'] + dy), fontsize=6.5, color=MUTED, ha=ha, va='center')
a1.set_xlim(-15, 400); a1.set_ylim(0, 100); a1.set_xlabel('CEM iterations per episode'); a1.set_ylabel('Success rate (%)')
a1.set_title('(a) Episodes 380–439'); grid(a1, 'both')
# (b) batch W: score gate vs random gate at matched budgets
sg = [('ericgate275', 'τ=275'), ('ericgate66', 'τ=66'), ('ericgate7', 'τ=6.7')]
rg = [('ericgaterand25', 'p=.25'), ('ericgaterand50', 'p=.5'), ('ericgaterand75', 'p=.75')]
for lst, col, lab in [(sg, OURS, 'score gate'), (rg, RAND, 'random gate')]:
    ss = [stat(c, W) for c, _ in lst]
    a2.errorbar([s['it'] for s in ss], [s['s'] for s in ss], yerr=[[s['s'] - s['lo'] for s in ss], [s['hi'] - s['s'] for s in ss]],
                fmt='-o', color=col, mec=DARK[col], ms=4.5, lw=1.4, capsize=1.5, label=lab)
    for s, (_, t) in zip(ss, lst):
        a2.annotate(t, (s['it'], s['s']), (4, -9 if col == RAND or t == 'τ=275' else 6), textcoords='offset points', fontsize=6.5, color=DARK[col])
s = stat('flowg50rtpixfree10m32', W)
a2.errorbar(s['it'], s['s'], yerr=[[s['s'] - s['lo']], [s['hi'] - s['s']]], fmt='D', color=INK, ms=4.5, capsize=1.5,
            label='always plan near / carrying')
a2.set_xlim(30, 140); a2.set_ylim(40, 100); a2.set_xlabel('CEM iterations per episode'); a2.legend(loc='lower right')
a2.set_title('(b) Matched budgets, episodes 320–379'); grid(a2, 'both')
f.tight_layout(w_pad=2, rect=(0, 0.05, 1, 1)); f.text(0.01, 0.005, FOOT, fontsize=6.2, color=MUTED); save(f, 'fig02_success_vs_compute')

# ---- Fig 3: where each controller fails --------------------------------------------------------------------------------
STG = ['approach', 'grasp', 'lift', 'carry', 'place', 'success']
SCOL = ['#4D4D4D', '#7F7F7F', '#A6A6A6', ORACLE, '#E2B39C', OURS]
f, ax = plt.subplots(figsize=(7, 1.9))
for i, (c, lab, *_) in enumerate(MAIN):
    cnt = Counter(e['furthest_phase'] for e in eps(c, Z)); n = sum(cnt.values()); left = 0
    for st, col in zip(STG, SCOL):
        v = 100 * cnt.get(st, 0) / n
        ax.barh(i, v, left=left, color=col, height=0.7, edgecolor='white', lw=0.6)
        if v >= 7:
            ax.text(left + v / 2, i, f'{v:.0f}', ha='center', va='center', fontsize=6.5,
                    color='white' if st not in ('lift', 'place') else INK)
        left += v
ax.set_yticks(range(len(MAIN)), [l for _, l, *_ in MAIN]); ax.set_xlim(0, 100); ax.set_xlabel('Episodes (%)')
ax.legend(handles=[Patch(color=c, label=('failed at ' + s) if s != 'success' else 'success') for s, c in zip(STG, SCOL)],
          ncol=6, loc='lower center', bbox_to_anchor=(0.4, 1.0), fontsize=6.8, handlelength=1, columnspacing=0.9)
ax.set_title('Furthest stage each episode reached', pad=18)
save(f, 'fig03_failure_stages')

# ---- Fig 4: why the gate works: guess cost by phase, and where each controller plans ----------------------------------
f, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.7), gridspec_kw=dict(width_ratios=[1.25, 1]))
dec = [r for e in RAW['z2gate_s1'] for r in e['replan_log'] if r.get('gate_c0') is not None]
bins = np.logspace(-2, 3.6, 45)
for ph in ['free', 'near', 'held']:
    v = np.array([r['gate_c0'] for r in dec if r['phase'] == ph])
    a1.hist(np.clip(v, 1.1e-2, 3.9e3), bins=bins, weights=np.full(len(v), 100 / len(v)), histtype='stepfilled',
            alpha=0.45, color=PH[ph], ec=PH[ph], lw=1.0, label=f'{PHL[ph]} (median {np.median(v):.1f}, n={len(v)})')
a1.axvline(66.1, color=INK, ls='--', lw=1); a1.text(58, a1.get_ylim()[1] * 0.62, 'τ = 66.1\nCEM runs →', fontsize=7, va='top', ha='right')
a1.set_xscale('log'); a1.set_xlabel("Guess cost c₀ = ‖ẑ(policy chunk) − waypoint‖²"); a1.set_ylabel('Decisions in phase (%)')
a1.legend(loc='upper left', fontsize=6.6); a1.set_title('(a) The world model scores the policy’s guess')
rows = [('z2gate_s1', 'Score gate', OURS), ('z2rand_s1', 'Random gate', RAND), ('z2held', 'Oracle: carrying only', ORACLE)]
x = np.arange(3); w = 0.26
for j, (c, lab, col) in enumerate(rows):
    ds = [r for e in RAW[c] for r in e['replan_log']]
    v = [100 * np.mean([r['iters'] > 0 for r in ds if r['phase'] == ph]) for ph in ['free', 'near', 'held']]
    b = a2.bar(x + (j - 1) * w, v, w, color=col, edgecolor=DARK[col], lw=0.8, label=lab)
    for r_, vv in zip(b, v):
        a2.text(r_.get_x() + r_.get_width() / 2, vv + 1.5, f'{vv:.0f}' if vv >= 1 or vv == 0 else f'{vv:.1f}', ha='center', fontsize=6.5, color=INK)
a2.set_xticks(x, [PHL[p] for p in ['free', 'near', 'held']]); a2.set_ylim(0, 110); a2.set_ylabel('Decisions where CEM runs (%)')
a2.legend(loc='upper left', fontsize=6.6); a2.set_title('(b) Where each controller plans'); grid(a2, 'y')
f.tight_layout(w_pad=2); save(f, 'fig04_why_the_gate_works')

# ---- Fig 5 + 6: one episode, filmstrips (frames from the renders; frame i = simulator step i) ---------------------------
import imageio
ROOTV = P('video_assets/episodes')
def frames(cfg, seed, steps):
    r = imageio.get_reader(os.path.join(ROOTV, 'single', f'{cfg}_{seed}.mp4'))
    n = r.count_frames(); out = []
    for s in steps:
        im = r.get_data(min(s, n - 1)); out.append(im[96:, :, :])  # drop the 96-px text header
    return out
def log(cfg, seed):
    for fn in glob.glob(os.path.join(ROOTV, 'results', f'cl_{cfg}_ep*.json')):
        for e in json.load(open(fn))['episodes']:
            if e['seed'] == seed:
                return e
SEED = 1385
eg = log('vgate', SEED); L = eg['replan_log']
f = plt.figure(figsize=(7, 3.4)); gs = f.add_gridspec(2, 6, height_ratios=[1, 1.15], hspace=0.12, wspace=0.05)
steps = [0, 20, 32, 47, 60, eg['steps']]
for k, (im, s) in enumerate(zip(frames('vgate', SEED, steps), steps)):
    a = f.add_subplot(gs[0, k]); a.imshow(im); a.set_xticks([]); a.set_yticks([])
    ph = L[min(s // 5, len(L) - 1)]['phase']
    for sp in a.spines.values():
        sp.set_visible(True); sp.set_color(PH[ph]); sp.set_linewidth(2)
    a.set_title(f'step {s}', fontsize=7, fontweight='normal', loc='center')
a = f.add_subplot(gs[1, :])
c0 = [r['gate_c0'] for r in L]
for i, r in enumerate(L):
    a.bar(i * 5 + 2.5, r['gate_c0'], width=4.2, color=PH[r['phase']], ec=INK if r['iters'] > 0 else 'none', lw=1.0,
          hatch='////' if r['iters'] > 0 else '')
a.set_yscale('log'); a.set_ylim(0.1, 3e4); a.axhline(66.1, color=INK, ls='--', lw=1); a.text(1, 80, 'τ = 66.1', va='bottom', fontsize=7)
for s in steps:
    a.axvline(s, color=GRID, lw=0.8, zorder=0)
a.set_xlim(0, eg['steps'] + 4); a.set_xlabel('Simulator step (one decision every 5 steps)'); a.set_ylabel('Guess cost c₀')
a.legend(handles=[Patch(color=PH[p], label=PHL[p]) for p in PH] + [Patch(fc='white', ec=INK, hatch='////', label='CEM ran')],
         ncol=4, loc='upper left', fontsize=6.8)
a.set_title(f'Score gate on episode {SEED} (task {SEED // 1000}): CEM runs on {sum(r["iters"] > 0 for r in L)} of {len(L)} '
            f'decisions, success at step {eg["steps"]}', fontsize=8.5)
save(f, 'fig05_episode_timeline')

ROWS = [('vplanall', 'Plan every step'), ('vrand', 'Random gate'), ('vgate', 'Score gate (ours)')]
steps = [0, 20, 35, 50, 71, 199]
f, axs = plt.subplots(len(ROWS), len(steps), figsize=(7, 3.3), gridspec_kw=dict(wspace=0.04, hspace=0.06))
for i, (cfg, lab) in enumerate(ROWS):
    e = log(cfg, SEED)
    for j, (im, s) in enumerate(zip(frames(cfg, SEED, steps), steps)):
        a = axs[i, j]; a.imshow(im); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        if s > e['steps']:
            a.imshow(np.full_like(im, 255)); a.text(0.5, 0.5, f"done at\nstep {e['steps']}", transform=a.transAxes,
                                                     ha='center', va='center', fontsize=7.5, color=OURS, fontweight='bold')
            for sp in a.spines.values():
                sp.set_visible(False)
        if i == 0:
            a.set_title(f'step {s}', fontsize=7, fontweight='normal', loc='center')
        if j == 0:
            a.set_ylabel(f"{lab}\n{'success' if e['success'] else 'failed'}\n{e['iters_total']} CEM iters", fontsize=7,
                         rotation=0, ha='right', va='center', labelpad=4)
f.suptitle(f'The same episode ({SEED}) under three controllers', x=0.125, ha='left', fontsize=9, fontweight='bold', y=1.0)
save(f, 'fig06_qualitative_comparison')

# ---- Fig 7: waypoint model x gate ---------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(3.4, 2.6))
for (cp, cg), lab, col in [(('z2ericplanall', 'z2ericgate'), 'original waypoints (goal anywhere)', ERIC),
                           (('zplanall', 'zgate'), 'waypoints on goals ≤ 50 steps (ours)', OURS)]:
    ss = [ST[cp], ST[cg]]
    ax.errorbar([0, 1], [s['s'] for s in ss], yerr=[[s['s'] - s['lo'] for s in ss], [s['hi'] - s['s'] for s in ss]],
                fmt='-o', color=col, mec=DARK[col], lw=1.6, ms=5, capsize=2, label=lab)
    for x_, s in zip([0, 1], ss):
        ax.text(x_ + (0.07 if x_ else -0.07), s['s'], f"{s['s']:.0f}%", ha='left' if x_ else 'right', va='center', fontsize=7, color=DARK[col])
ax.set_xticks([0, 1], ['plan every step', 'score gate']); ax.set_xlim(-0.45, 1.45); ax.set_ylim(0, 100)
ax.set_ylabel('Success rate (%)'); ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.12), fontsize=6.5); grid(ax, 'y')
ax.set_title('Waypoint model × gate (episodes 380–439)', fontsize=8.5)
save(f, 'fig07_waypoints_x_gate')

# ---- Fig 8: goal horizon --------------------------------------------------------------------------------------------------
H = [("anywhere\n(original)", 'flowpixfree10m32'), ('200', 'flowg200pixfree10m32'), ('100', 'flowg100pixfree10m32'),
     ('50', 'flowg50pixfree10m32'), ('25', 'flowg25pixfree10m32')]
f, ax = plt.subplots(figsize=(3.4, 2.6))
ss = []
for _, c in H:
    bl = [b for g in (T, F, U) for b in g if (c, b) in EP]
    ss.append(stat(c, bl))
ax.errorbar(range(5), [s['s'] for s in ss], yerr=[[s['s'] - s['lo'] for s in ss], [s['hi'] - s['s'] for s in ss]],
            fmt='-o', color=OURS, lw=1.6, ms=5, capsize=2)
for i, s in enumerate(ss):
    ax.text(i, s['hi'] + 2, f"{s['s']:.1f}%\nn={s['n']}", ha='center', fontsize=6.3, color=INK)
ax.set_xticks(range(5), [h for h, _ in H]); ax.set_ylim(40, 105); grid(ax, 'y')
ax.set_xlabel('Waypoint model trained on goals within N steps'); ax.set_ylabel('Success rate (%)')
ax.set_title('Near-goal waypoint training', fontsize=8.5)
save(f, 'fig08_goal_horizon')

# ---- Fig 9: per-task success ------------------------------------------------------------------------------------------------
f, ax = plt.subplots(figsize=(4.6, 1.9))
M = np.array([[100 * np.mean([int(e['success']) for e in eps(c, Z) if int(e['task']) == t]) for t in range(1, 6)] for c, *_ in MAIN])
im = ax.imshow(M, cmap=mpl.colors.LinearSegmentedColormap.from_list('slate', ['#FFFFFF', '#C9D7E1', OURS, '#1E3A4C']), vmin=0, vmax=100, aspect='auto')
for i in range(M.shape[0]):
    for j in range(5):
        ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=6.8, color='white' if M[i, j] > 60 else INK)
ax.set_xticks(range(5), [f'task {t}' for t in range(1, 6)]); ax.set_yticks(range(len(MAIN)), [l for _, l, *_ in MAIN])
ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = f.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label('Success (%)'); cb.outline.set_visible(False)
ax.set_title('Success per task (60 episodes per cell)', fontsize=8.5)
save(f, 'fig09_per_task')

# ---- Fig 10: paired effects (forest plot) ------------------------------------------------------------------------------------
PT = {(r['a'], r['b'], r['episode_blocks']): r for r in csv.DictReader(open(P('report_data/paired_tests.csv')))}
FR = [(('zgate', 'zrand', '380/400/420'), 'vs random gate, seed 0 (H1, Z)'),
      (('z2gate_s1', 'z2rand_s1', '380/400/420'), 'vs random gate, seed 1 (H4, Z2)'),
      (('zgate', 'zplanall', '380/400/420'), 'vs plan every step (H2, Z)'),
      (('zgate', 'z2nearheld', '380/400/420'), 'vs oracle: near or carrying (H3, Z2)'),
      (('zgate', 'z2held', '380/400/420'), 'vs oracle: carrying only (H3, Z2)'),
      (('zgate', 'z2gate_s1', '380/400/420'), 'seed 0 vs seed 1 of itself (Z2)'),
      (('ericgate66', 'ericgaterand50', '320/340/360'), 'vs random gate p = 0.5 (H1, W)'),
      (('ericgate66', 'flowg50rtpixfree10m32', '320/340/360'), 'vs always plan near / carrying (H2, W)')]
f, ax = plt.subplots(figsize=(7, 2.7))
for i, (k, lab) in enumerate(FR[::-1]):
    r = PT[k]; d, lo, hi = float(r['diff_pct_points']), float(r['boot95_low']), float(r['boot95_high'])
    col = OURS if lo > 0 else MUTED
    ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt='o', color=col, ms=4.5, capsize=2, lw=1.2)
    p = float(r['mcnemar_exact_p']); ps = 'p < 10⁻⁶' if p < 1e-6 else f'p = {p:.2g}'
    ax.text(73, i, f"{d:+.1f} [{lo:.1f}, {hi:.1f}]   {r['only_a']} vs {r['only_b']}   {ps}", va='center', fontsize=6.8, color=INK)
ax.axvline(0, color=INK, lw=0.8); ax.axvspan(-3, 3, color=GRID, zorder=0)
ax.set_yticks(range(len(FR)), [l for _, l in FR[::-1]]); ax.set_xlim(-20, 72)
ax.set_xlabel('Score gate minus comparison, success (percentage points), paired bootstrap 95% CI')
ax.text(73, len(FR) - 0.3, 'diff [95% CI]   gate only vs other only   McNemar', fontsize=6.5, color=MUTED, va='bottom')
ax.set_title('Paired comparisons (300 episodes each; grey band = ±3 points)')
save(f, 'fig10_paired_effects')

# ---- Fig 11: build ladder -----------------------------------------------------------------------------------------------------
LAD = [('Image policy\nalone', 'fixed0', T), ('Original\nhierarchy', 'flow10', T), ('+ gripper\nfix', 'flowgrip10', T),
       ('+ 8 waypoint\nsamples', 'flowgrip10m8', T), ('+ 32\nsamples', 'flowgrip10m32', T),
       ('+ waypoints\non goals ≤ 50', 'yplanall', T), ('+ score gate\n(ours)', 'yplanallgate66', W)]
f, ax = plt.subplots(figsize=(7, 2.5))
for i, (lab, c, bl) in enumerate(LAD):
    s = stat(c, bl); col = OURS if i == len(LAD) - 1 else BASE
    ax.bar(i, s['s'], color=col, edgecolor=DARK[col], lw=0.8, width=0.62)
    ax.errorbar(i, s['s'], yerr=[[s['s'] - s['lo']], [s['hi'] - s['s']]], color=INK, lw=0.8, capsize=2)
    ax.text(i, s['hi'] + 2, f"{s['s']:.1f}%", ha='center', fontsize=7.5, fontweight='bold', color=INK)
ax.set_xticks(range(len(LAD)), [l for l, *_ in LAD]); ax.set_ylim(0, 105); ax.set_ylabel('Success rate (%)'); grid(ax, 'y')
ax.set_title('Building the system, one change per bar (300 episodes each; last bar on episodes 320–379)')
save(f, 'fig11_build_ladder')
