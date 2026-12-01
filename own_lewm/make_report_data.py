"""Build analysis-ready tables for the final report from every closed-loop result in the repo.

Usage (from own_lewm/):  python make_report_data.py ../report_data
Needs numpy and scipy. Writes:
  episodes.csv      one row per episode of every run (all configs, all episode blocks)
  configs.csv       one row per config x episode-block group: success, 95% CI, CEM iterations, job file, key settings
  brief_tables.csv  every success number in FINAL_REPORT_BRIEF.md's main tables, recomputed from the episodes
  paired_tests.csv  the brief's paired comparisons: exact McNemar and a paired bootstrap CI, recomputed
  jobs.csv          every job file: batch, episodes, pre-registration header line, configs it ran
Sources: results/compute_cuda/compact_cuda.json (all single-cube CUDA runs), results/compute_cudaX/ (two cubes),
results/compute/ (the early local runs, oracle waypoints).
"""
import csv, glob, json, os, re, sys
import numpy as np
from scipy.stats import binomtest

OUT = sys.argv[1] if len(sys.argv) > 1 else '../report_data'
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda *p: os.path.join(HERE, *p)

# ---- load every run as {config: {block: dict(args, summary, eps=[dict])}} -------------------------------------------
RUNS = {}
C = json.load(open(R('results/compute_cuda/compact_cuda.json')))
for cfg, blocks in C.items():
    for b, d in blocks.items():
        eps = [dict(seed=e[0], success=bool(e[1]), replans=e[2], cem_iters=e[3], furthest_phase=e[4], steps=None,
                    plan_sec=None) for e in d['episodes']]
        RUNS.setdefault(('cuda_single', cfg), {})[b] = dict(args=d['args'], summary=d['summary'], eps=eps)
for src, folder in [('cuda_two_cube', 'results/compute_cudaX'), ('local_early', 'results/compute')]:
    for f in sorted(glob.glob(R(folder, 'cl_*_ep*-*.json'))):
        m = re.match(r'cl_(.+)_ep(\d+)-(\d+)\.json', os.path.basename(f)); d = json.load(open(f))
        eps = [dict(seed=e['seed'], success=bool(e['success']), replans=e.get('replans'), cem_iters=e.get('iters_total'),
                    furthest_phase=e.get('phase'), steps=e.get('steps'), plan_sec=e.get('plan_sec')) for e in d['episodes']]
        RUNS.setdefault((src, m.group(1)), {})[m.group(2)] = dict(args=d.get('args', {}), summary=d.get('summary', {}), eps=eps)

# ---- job files ----------------------------------------------------------------------------------------------------
JOBS, CFG_JOB = [], {}
for f in sorted(glob.glob(R('jobs*.txt'))):
    lines = open(f).read().splitlines(); hdr = [l for l in lines if l.startswith('#')]
    body = [l.split() for l in lines if l.strip() and not l.startswith('#')]
    cfgs = sorted({l[0] for l in body}); firsts = sorted({int(l[1]) for l in body if len(l) > 1 and l[1].isdigit()})
    JOBS.append(dict(job_file='own_lewm/' + os.path.basename(f), pre_registered='PRE-REGISTERED' in ' '.join(hdr[:2]),
                     first_episode_blocks=' '.join(map(str, firsts)), header=hdr[0].lstrip('# ') if hdr else '',
                     configs=' '.join(cfgs)))
    for c in cfgs:
        CFG_JOB.setdefault(c, []).append('own_lewm/' + os.path.basename(f))

GROUPS = {'test (0/40/60)': ['0', '40', '60'], 'fresh (80/100/120)': ['80', '100', '120'],
          'untouched (140/160/180)': ['140', '160', '180'], '200-259': ['200', '220', '240'],
          '260-319': ['260', '280', '300'], '320-379 (batch W/Y)': ['320', '340', '360'],
          '380-439 (batch Z/Z2)': ['380', '400', '420']}


def episodes(key, blocks):
    run = RUNS[key]
    return [e for b in blocks for e in run[b]['eps']] if all(b in run for b in blocks) else None


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def side(cfg, args):
    return bool(args.get('latent_policy')) or 'lat' in cfg or 'gcidm' in cfg


KEYS = ['waypoints', 'flow', 'flow_samples', 'rule', 'iters', 'phase_iters', 'policy_gripper', 'held_from', 'cem_gate',
        'cem_gate_thresh', 'cem_gate_p', 'torch_seed', 'gcbc', 'latent_policy', 'policy_goal', 'flow_goal', 'env']

# ---- episodes.csv -------------------------------------------------------------------------------------------------
with open(os.path.join(OUT, 'episodes.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['source', 'config', 'block', 'seed', 'task', 'episode', 'success', 'replans', 'cem_iters',
                'furthest_phase', 'steps', 'plan_sec', 'latent_policy_side_result'])
    for (src, cfg), run in sorted(RUNS.items()):
        for b in sorted(run, key=int):
            sd = side(cfg, run[b]['args'])
            for e in run[b]['eps']:
                w.writerow([src, cfg, b, e['seed'], e['seed'] // 1000, e['seed'] % 1000, int(e['success']), e['replans'],
                            e['cem_iters'], e['furthest_phase'], e['steps'],
                            '' if e['plan_sec'] is None else round(e['plan_sec'], 3), int(sd)])

# ---- configs.csv --------------------------------------------------------------------------------------------------
with open(os.path.join(OUT, 'configs.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['source', 'config', 'episode_group', 'n', 'success_pct', 'ci95_low', 'ci95_high', 'cem_iters_per_episode',
                'cem_iters_per_decision', 'plan_sec_per_episode', 'latent_policy_side_result', 'job_files'] + KEYS)
    for (src, cfg), run in sorted(RUNS.items()):
        groups = dict(GROUPS) if src == 'cuda_single' else {}
        if src != 'cuda_single':
            groups = {'all blocks (' + '/'.join(sorted(run, key=int)) + ')': sorted(run, key=int)}
        for g, bl in groups.items():
            eps = episodes((src, cfg), bl)
            if not eps:
                continue
            n = len(eps); k = sum(e['success'] for e in eps); lo, hi = wilson(k, n)
            it = [e['cem_iters'] for e in eps if e['cem_iters'] is not None]
            rp = [e['replans'] for e in eps if e['replans']]
            ps = [run[b]['summary'].get('plan_sec_per_episode') for b in bl]
            args = run[bl[0]]['args']
            w.writerow([src, cfg, g, n, round(100 * k / n, 1), round(lo, 1), round(hi, 1),
                        round(np.mean(it), 1) if it else '', round(sum(it) / sum(rp), 2) if rp and it else '',
                        round(np.mean(ps), 2) if all(p is not None for p in ps) else '', int(side(cfg, args)),
                        ' '.join(CFG_JOB.get(cfg, []))] +
                       [os.path.basename(str(args.get(x))) if x in ('flow', 'gcbc', 'latent_policy') and args.get(x)
                        else args.get(x, '') for x in KEYS])

# ---- brief_tables.csv: the brief's main numbers, recomputed --------------------------------------------------------
Z, W, T = GROUPS['380-439 (batch Z/Z2)'], GROUPS['320-379 (batch W/Y)'], GROUPS['test (0/40/60)']
F, U = GROUPS['fresh (80/100/120)'], GROUPS['untouched (140/160/180)']
BRIEF = [
    ('5.1 batch Z (headline)', 'Score gate', 'zgate', Z, 90.3),
    ('5.1 batch Z (headline)', 'Random gate p=0.32', 'zrand', Z, 43.7),
    ('5.1 batch Z (headline)', 'Plan at every decision', 'zplanall', Z, 28.0),
    ('5.1 batch Z (headline)', 'Score gate + held detector', 'zgateheld', Z, 90.3),
    ('5.1 batch Z2', 'Score gate, second CEM seed', 'z2gate_s1', Z, 89.7),
    ('5.1 batch Z2', 'Privileged: plan only while held', 'z2held', Z, 91.3),
    ('5.1 batch Z2', 'Privileged: plan near or while held', 'z2nearheld', Z, 80.7),
    ('5.1 batch Z2', 'Random gate, second CEM seed', 'z2rand_s1', Z, 39.0),
    ('5.1 batch Z2', 'Image policy alone', 'z2policy', Z, 16.7),
    ("5.1 batch Z2", "Eric's waypoints + score gate", 'z2ericgate', Z, 50.0),
    ("5.1 batch Z2", "Eric's waypoints + plan everywhere", 'z2ericplanall', Z, 33.0),
    ('5.1 batch Y', 'Plan at every decision (held-detector gripper rule)', 'yplanall', W, 59.0),
    ('5.1 batch Y', 'Score gate tau=66.1 (held-detector gripper rule)', 'yplanallgate66', W, 90.0),
    ('5.1 batch Y', 'Plan at every decision, test blocks', 'yplanall', T, 57.3),
    ('5.2 batch W', 'Always plan (free-space detector)', 'flowg50rtpixfree10m32', W, 90.3),
    ('5.2 batch W', 'Score gate tau=66.1', 'ericgate66', W, 90.0),
    ('5.2 batch W', 'Random gate p=0.5', 'ericgaterand50', W, 68.7),
    ('5.2 batch W', 'Score gate tau=6.65', 'ericgate7', W, 89.0),
    ('5.2 batch W', 'Random gate p=0.75', 'ericgaterand75', W, 84.0),
    ('5.2 batch W', 'Score gate tau=274.7', 'ericgate275', W, 81.7),
    ('5.2 batch W', 'Random gate p=0.25', 'ericgaterand25', W, 52.7),
    ('5.2 batch W', 'Hand-written rule: plan only while held', 'ericgateheld', W, 87.3),
    ('5.2 exploratory', 'Score gate tau=66.1, episodes 260-319', 'ericgate66', GROUPS['260-319'], 92.0),
    ('5.2 exploratory', 'Random gate p=0.5, episodes 260-319', 'ericgaterand', GROUPS['260-319'], 71.7),
    ("5.3 goal horizon", "Eric's checkpoint (goal anywhere), test", 'flowpixfree10m32', T, 55.7),
    ("5.3 goal horizon", "Eric's checkpoint, fresh", 'flowpixfree10m32', F, 59.0),
    ("5.3 goal horizon", "Eric's checkpoint, untouched", 'flowpixfree10m32', U, 55.0),
    ('5.3 goal horizon', 'Goal anywhere retrained, test', 'flowg0pixfree10m32', T, 52.0),
    ('5.3 goal horizon', 'Goals within 200, test', 'flowg200pixfree10m32', T, 72.0),
    ('5.3 goal horizon', 'Goals within 100, untouched (pre-registered)', 'flowg100pixfree10m32', U, 83.0),
    ('5.3 goal horizon', 'Goals within 100, second training seed, test', 'flowg100s1pixfree10m32', T, 81.7),
    ('5.3 goal horizon', 'Goals within 50, test', 'flowg50pixfree10m32', T, 89.0),
    ('5.3 goal horizon', 'Goals within 50, untouched', 'flowg50pixfree10m32', U, 87.3),
    ('5.3 goal horizon', 'Goals within 50 retrained (saved checkpoint), test', 'flowg50rtpixfree10m32', T, 89.3),
    ('5.3 goal horizon', 'Goals within 25, test', 'flowg25pixfree10m32', T, 84.7),
    ('5.4 policy vs planning', 'Image policy alone, test', 'fixed0', T, 14.0),
    ('5.4 policy vs planning', 'Image policy alone, 320-379', 'ygcbcalone', W, 20.3),
    ('5.4 policy vs planning', 'Waypoint controller, CEM never runs', 'flowg50rtnocempixfree10m32', GROUPS['200-259'], 15.0),
    ('5.4 policy vs planning', 'Waypoint controller with CEM', 'flowg50rtpixfree10m32', GROUPS['200-259'], 89.7),
    ('5.5 build ladder', 'Image policy alone', 'fixed0', T, 14.0),
    ('5.5 build ladder', 'Original hierarchy', 'flow10', T, 9.0),
    ('5.5 build ladder', '+ gripper fix', 'flowgrip10', T, 12.7),
    ('5.5 build ladder', '+ 8 waypoint samples', 'flowgrip10m8', T, 34.0),
    ('5.5 build ladder', '+ 32 samples', 'flowgrip10m32', T, 42.7),
    ('5.5 build ladder', '+ waypoints on goals within 50 (plan everywhere)', 'yplanall', T, 57.3),
    ('5.5 build ladder', '+ score gate (episodes 320-379)', 'yplanallgate66', W, 90.0),
    ('5.6 policy variants', 'Policy on goals within 50, alone, test', 'pol50alone', T, 68.0),
    ('5.6 policy variants', 'Image-only phase split', 'imgsplit', W, 94.3),
    ('5.6 policy variants', 'Image-only phase split, CEM off', 'imgsplitnocem', W, 71.3),
]
with open(os.path.join(OUT, 'brief_tables.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['brief_section', 'row', 'config', 'episode_blocks', 'n', 'success_pct', 'ci95_low', 'ci95_high',
                'cem_iters_per_episode', 'brief_says', 'matches'])
    for sec, lab, cfg, bl, said in BRIEF:
        eps = episodes(('cuda_single', cfg), bl)
        n = len(eps); k = sum(e['success'] for e in eps); lo, hi = wilson(k, n); s = round(100 * k / n, 1)
        w.writerow([sec, lab, cfg, '/'.join(bl), n, s, round(lo, 1), round(hi, 1),
                    round(np.mean([e['cem_iters'] for e in eps]), 1), said, int(abs(s - said) < 0.05)])
        if abs(s - said) >= 0.05:
            print(f'MISMATCH {sec} {lab}: recomputed {s} vs brief {said}')

# ---- paired_tests.csv ---------------------------------------------------------------------------------------------
PAIRS = [('zgate', 'zrand', Z, 'H1 batch Z (pre-registered)'), ('zgate', 'zplanall', Z, 'H2 batch Z (pre-registered)'),
         ('zgate', 'zgateheld', Z, 'batch Z exploratory'), ('zgate', 'z2held', Z, 'H3 batch Z2 (pre-registered)'),
         ('zgate', 'z2nearheld', Z, 'H3 batch Z2 (pre-registered)'), ('z2gate_s1', 'z2rand_s1', Z, 'H4 batch Z2 (pre-registered)'),
         ('zgate', 'z2gate_s1', Z, 'batch Z2 seed check'), ('z2gate_s1', 'z2held', Z, 'batch Z2'),
         ('z2ericgate', 'z2ericplanall', Z, 'batch Z2 exploratory 2x2'), ('zgate', 'z2ericgate', Z, 'batch Z2 exploratory 2x2'),
         ('zplanall', 'z2ericplanall', Z, 'batch Z2 exploratory 2x2'), ('zgate', 'z2policy', Z, 'batch Z2'),
         ('yplanallgate66', 'yplanall', W, 'batch Y'), ('ericgate66', 'ericgaterand50', W, 'H1 batch W (pre-registered)'),
         ('ericgate66', 'flowg50rtpixfree10m32', W, 'H2 batch W (pre-registered)'),
         ('ericgate7', 'ericgaterand75', W, 'batch W sweep'), ('ericgate275', 'ericgaterand25', W, 'batch W sweep'),
         ('ericgateheld', 'ericgate66', W, 'batch W exploratory'),
         ('flowg100pixfree10m32', 'flowpixfree10m32', U, 'goal horizon (pre-registered, untouched episodes)'),
         ('flowg50pixfree10m32', 'flowpixfree10m32', T + F + U, 'goal horizon, all 900')]
rng = np.random.default_rng(0)
with open(os.path.join(OUT, 'paired_tests.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['a', 'b', 'context', 'episode_blocks', 'n_paired', 'a_success_pct', 'b_success_pct', 'only_a', 'only_b',
                'mcnemar_exact_p', 'diff_pct_points', 'boot95_low', 'boot95_high'])
    for a, b, ctx, bl in [(p[0], p[1], p[3], p[2]) for p in PAIRS]:
        ea = {e['seed']: e['success'] for e in episodes(('cuda_single', a), bl)}
        eb = {e['seed']: e['success'] for e in episodes(('cuda_single', b), bl)}
        ks = sorted(set(ea) & set(eb)); x = np.array([ea[k] for k in ks], float); y = np.array([eb[k] for k in ks], float)
        n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
        d = x - y; bs = [100 * d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
        w.writerow([a, b, ctx, '/'.join(bl), len(ks), round(100 * x.mean(), 1), round(100 * y.mean(), 1), n10, n01,
                    f'{p:.3g}', round(100 * d.mean(), 1), round(np.percentile(bs, 2.5), 1), round(np.percentile(bs, 97.5), 1)])

with open(os.path.join(OUT, 'jobs.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(JOBS[0])); w.writeheader(); w.writerows(JOBS)
print(f'{len(RUNS)} configs, {sum(len(e["eps"]) for r in RUNS.values() for e in r.values())} episodes -> {OUT}')
