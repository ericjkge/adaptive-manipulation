"""Turns episodes saved by closed_loop_budget.py --save-frames into labelled MP4s for the project video.

Input: ROOT/<config>/ep_<seed>.npz for each config (the front-camera render, per-step phase, per-decision CEM iterations and
gate cost, the goal image). Output in OUT:
  single/<config>_<seed>.mp4      one episode, with a header (controller, step, whether this chunk was planned, CEM
                                  iterations so far) and the goal image in the corner;
  compare/<seed>.mp4              the same episode under every config, side by side (shorter runs hold their last frame);
  index.json                      per episode: success, steps, CEM iterations, decisions planned.
Usage: python make_episode_videos.py ROOT OUT --configs name=Label ... [--fps 20]
"""
import os, sys, json, glob, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('out')
ap.add_argument('--configs', nargs='+', required=True, help='dir=Label pairs, in display order')
ap.add_argument('--fps', type=int, default=20)
ap.add_argument('--hold', type=int, default=30, help='frames to hold the final frame')
ap.add_argument('--upscale', type=int, default=1, help='nearest-neighbour upscale of the render (for 192 px renders)')
a = ap.parse_args()
CFG = [c.split('=', 1) for c in a.configs]


def font(size):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        import matplotlib
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), 'fonts/ttf/DejaVuSans-Bold.ttf'), size)
    except Exception:
        return ImageFont.load_default(size=size)


F1, F2 = font(18), font(14)
PLAN, SKIP, OK, BAD, INK, BG = (230, 120, 20), (120, 120, 120), (30, 150, 70), (200, 40, 40), (20, 20, 20), (248, 248, 246)


def annotate(ep, label):
    hi, iters, succ = ep['hi'], ep['iters'], bool(ep['success'])
    if a.upscale > 1:
        hi = hi.repeat(a.upscale, axis=1).repeat(a.upscale, axis=2)
    n, S, H = len(hi), hi.shape[1], 96
    goal = Image.fromarray(ep['goal']).resize((S // 4, S // 4), Image.NEAREST) if 'goal' in ep else None
    cum = np.concatenate([[0], np.cumsum(iters)])
    out = []
    for i in range(n):
        d = max(0, (i - 1) // 5); d = min(d, len(iters) - 1)
        planned = iters[d] > 0
        im = Image.new('RGB', (S, S + H), BG)
        im.paste(Image.fromarray(hi[i]), (0, H))
        dr = ImageDraw.Draw(im)
        dr.text((8, 6), label, font=F1, fill=INK)
        dr.text((8, 34), f'step {i}   |   CEM iterations so far: {int(cum[d + 1] if planned else cum[d])}', font=F2,
                fill=(90, 90, 90))
        tag = f'CEM planning ({iters[d]} iters)' if planned else 'policy action, no planning'
        dr.rectangle([0, 58, S, H - 2], fill=PLAN if planned else (225, 225, 222))
        dr.text((8, 66), tag, font=F2, fill=(255, 255, 255) if planned else (70, 70, 70))
        if goal is not None:
            im.paste(goal, (S - goal.width - 4, H + 4))
            dr.rectangle([S - goal.width - 5, H + 3, S - 4, H + 4 + goal.height], outline=INK)
            dr.text((S - goal.width // 2 - 4, H + 6 + goal.height), 'goal', font=F2, fill=(255, 255, 255), anchor='ma')
        out.append(np.asarray(im))
    last = Image.fromarray(out[-1]).copy(); dr = ImageDraw.Draw(last)
    msg = 'SUCCESS' if succ else 'FAILED (time limit)'
    w = dr.textlength(msg, font=F1)
    y = H + S - 56
    dr.rectangle([S / 2 - w / 2 - 12, y, S / 2 + w / 2 + 12, y + 36], fill=OK if succ else BAD)
    dr.text((S / 2, y + 6), msg, font=F1, fill=(255, 255, 255), anchor='ma')
    out += [np.asarray(last)] * a.hold
    return out


def write(path, frames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.mimwrite(path, frames, fps=a.fps, codec='libx264', quality=8, macro_block_size=2)


seeds = sorted({int(os.path.basename(p)[3:-4]) for d, _ in CFG for p in glob.glob(os.path.join(a.root, d, 'ep_*.npz'))})
index = {}
for seed in seeds:
    clips = []
    for d, label in CFG:
        p = os.path.join(a.root, d, f'ep_{seed}.npz')
        if not os.path.exists(p):
            continue
        ep = dict(np.load(p))
        fr = annotate(ep, label)
        write(os.path.join(a.out, 'single', f'{d}_{seed}.mp4'), fr)
        it = ep['iters']
        index.setdefault(str(seed), {})[d] = dict(success=bool(ep['success']), steps=len(ep['hi']) - 1,
                                                 cem_iters=int(it.sum()), decisions=len(it), planned=int((it > 0).sum()))
        clips.append(fr)
    if len(clips) > 1:
        L = max(len(c) for c in clips)
        clips = [c + [c[-1]] * (L - len(c)) for c in clips]
        gap = np.full((clips[0][0].shape[0], 6, 3), 255, np.uint8)
        comp = [np.concatenate(sum([[c[i], gap] for c in clips], [])[:-1], axis=1) for i in range(L)]
        write(os.path.join(a.out, 'compare', f'{seed}.mp4'), comp)
    print(seed, {k: v['success'] for k, v in index[str(seed)].items()}, flush=True)
json.dump(index, open(os.path.join(a.out, 'index.json'), 'w'), indent=1)
print('VIDEOS_DONE', len(seeds))
