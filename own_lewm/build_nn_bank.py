"""Build the frame bank for --policy-goal nn: a random subset of the play dataset's training frames with their LeWM latents.
Usage: python build_nn_bank.py LATENTS_TRAIN.pt OUT_PREFIX [N]  (latents from the train_latent_policy / train_waypoint_flow cache)."""
import sys, numpy as np, torch
from common import load_split
z = torch.load(sys.argv[1], map_location='cpu')['z']
d = load_split('visual-cube-single-play-v0', 'train', 'cpu'); assert len(d['obs']) == len(z)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
idx = np.sort(np.random.default_rng(0).choice(len(z), n, replace=False))
np.save(sys.argv[2] + '_obs.npy', d['obs'][idx].numpy()); np.save(sys.argv[2] + '_z.npy', z[idx].numpy().astype(np.float16))
print('bank', n, 'frames')
