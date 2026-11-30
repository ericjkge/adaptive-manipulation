"""Learned "lost" detector for closed_loop_budget.py --rule lost_learned.
Distils the privileged lost label (cube not lifted, end effector > 5 cm from it, d_wp > 100) into a logistic classifier
on what the planner sees: the current latent z0 (192-d) and log(1 + d_wp). Trained on closed-loop replans from
calibration episodes (saved with --save-latents); evaluated on a held-out split by episode.
--label free trains a "free space" detector (privileged phase free: cube not lifted, gripper > 5 cm from it), used
with --rule lost_learned as "policy drives in free space". --label held trains the "held" detector for --held-from learned instead (label: privileged phase held, i.e. cube lifted);
it also reports the gripper-contact proprio as a baseline detector.
With flow waypoints the npz also holds d_wp_or (distance to the oracle waypoint, logged for diagnostics): the lost LABEL
then uses it (lost = the expert path has moved past the robot), while the FEATURE stays log d_wp to the waypoint in use.
Usage: python train_lost_clf.py lat_train.npz [more.npz ...] --out lost_clf.pt [--label held]
"""
import argparse, numpy as np, torch
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument('npz', nargs='+'); ap.add_argument('--out', required=True)
ap.add_argument('--lost-dist', type=float, default=100.0); ap.add_argument('--l2', type=float, default=1e-3)
ap.add_argument('--label', choices=['lost', 'held', 'free'], default='lost')
ap.add_argument('--zonly', action='store_true', help='features: the latent alone (no log d_wp, so no dependence on the waypoint source)')
a = ap.parse_args()
Z, D, P, S, CT, DL = [], [], [], [], [], []
for f in a.npz:
    d = np.load(f); Z.append(d['z']); D.append(d['d_wp']); P.append(d['phase']); S.append(d['seed'])
    DL.append(d['d_wp_or'] if 'd_wp_or' in d else d['d_wp'])
    CT.append(d['contact'] if 'contact' in d else np.full(len(d['seed']), np.nan))
Z, D, P, S, CT, DL = map(np.concatenate, (Z, D, P, S, CT, DL))
X = (Z if a.zonly else np.concatenate([Z, np.log1p(D)[:, None]], 1)).astype(np.float32)
y = (((P == 'free') & (DL > a.lost_dist)) if a.label == 'lost' else (P == 'held') if a.label == 'held' else (P == 'free')).astype(np.float32)
eps = np.unique(S); rng = np.random.default_rng(0); te = set(rng.choice(eps, len(eps) // 4, replace=False))
m_te = np.array([s in te for s in S])
mu, sd = X[~m_te].mean(0), X[~m_te].std(0) + 1e-6
def fit(Xtr, ytr):
    Xt = torch.tensor((Xtr - mu) / sd); yt = torch.tensor(ytr)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); l = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt) + a.l2 * w.pow(2).sum(); l.backward(); return l
    opt.step(closure); return w.detach(), b.detach()
w, b = fit(X[~m_te], y[~m_te])
pt = torch.sigmoid(torch.tensor((X[m_te] - mu) / sd) @ w + b).numpy()
print(f'replans {len(y)} ({a.label} {y.mean():.2f}), episodes {len(eps)}; held-out episodes {len(te)}')
print(f'held-out AUROC {roc_auc_score(y[m_te], pt):.3f}  acc@0.5 {((pt > .5) == y[m_te]).mean():.3f}  '
      f'false-lost rate on non-lost {((pt > .5) & (y[m_te] == 0)).sum() / max(1, (y[m_te] == 0).sum()):.3f}  '
      f'missed lost {((pt <= .5) & (y[m_te] == 1)).sum() / max(1, y[m_te].sum()):.3f}')
# baseline: d_wp alone
print(f'd_wp-only AUROC {roc_auc_score(y[m_te], D[m_te]):.3f}')
if a.label == 'held' and not np.isnan(CT).any():
    c = CT[m_te].astype(bool); yt = y[m_te].astype(bool)
    print(f'contact proprio as held detector: acc {(c == yt).mean():.3f}  false-held {(c & ~yt).sum() / max(1, (~yt).sum()):.3f}  '
          f'missed held {(~c & yt).sum() / max(1, yt.sum()):.3f}')
    p5 = pt > .5
    print(f'learned at 0.5: false-held {(p5 & ~yt).sum() / max(1, (~yt).sum()):.3f}  missed held {(~p5 & yt).sum() / max(1, yt.sum()):.3f}')
w, b = fit(X, y)  # refit on all calibration data
torch.save(dict(mu=torch.tensor(mu), sd=torch.tensor(sd), w=w, b=b), a.out); print('saved', a.out)
