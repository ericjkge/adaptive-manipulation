"""Compact per-episode export of closed-loop result files (for copying results off a remote machine).
Usage: python export_compact.py results/compute_cuda out.json
Writes {config: {block: {summary, args, episodes: [seed, success, replans, iters_total, phase, recoveries,
lost_replans, held_replans, held_signal_false, held_signal_missed]}}}; the last two count replans where the
'held' signal used for --policy-gripper held fired while the cube was not lifted / did not fire while it was (null if not logged).
Field 6 (lost replans) uses the distance to the ORACLE waypoint (d_wp_or) when logged, else d_wp. Field 9 counts missed
"held" only on replans that planned (iters > 0): on policy-fallback replans the policy owns the gripper anyway.
Field 10 (learned waypoints only, else null): per-phase median of d_or = ||z_flow - z_oracle||^2 in the episode.
"""
import glob, json, os, re, sys
import numpy as np


def d_or(e):
    if not any(r.get('d_or') is not None for r in e['replan_log']):
        return None
    return {p: float(np.median(v)) for p in ['free', 'near', 'held']
            if (v := [r['d_or'] for r in e['replan_log'] if r['phase'] == p and r.get('d_or') is not None])}

out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], 'cl_*_ep*-*.json'))):
    m = re.match(r'cl_(.+)_ep(\d+)-(\d+)\.json', os.path.basename(f))
    d = json.load(open(f))
    eps = [[e['seed'], e['success'], e['replans'], e['iters_total'], e['phase'], e.get('recoveries', 0),
            sum(1 for r in e['replan_log'] if r['phase'] == 'free' and (r.get('d_wp_or', r.get('d_wp')) or 0) > 100),
            sum(1 for r in e['replan_log'] if r['phase'] == 'held'),
            sum(1 for r in e['replan_log'] if r.get('held') and r['phase'] != 'held') if any('held' in r for r in e['replan_log']) else None,
            sum(1 for r in e['replan_log'] if r.get('held') is False and r['phase'] == 'held' and r['iters'] > 0)
            if any('held' in r for r in e['replan_log']) else None, d_or(e)] for e in d['episodes']]
    out.setdefault(m.group(1), {})[m.group(2)] = dict(summary=d['summary'], args=d['args'], episodes=eps)
json.dump(out, open(sys.argv[2], 'w'))
print('configs', {k: sorted(v) for k, v in out.items()})
