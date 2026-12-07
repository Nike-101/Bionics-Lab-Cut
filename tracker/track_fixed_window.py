"""Hindlimb tracking with a FIXED window (no per-frame zoom / no camera shake).

Why: the previous version re-centred a zoomed crop on every frame with an
image-lookup guess of the hip. When that guess landed on the head, the
hindlimb left the crop and the markers were placed on the wrong anatomy, and
the frame-to-frame re-centring made the video shaky.

Here the camera is static and the rat always walks the same corridor, so one
fixed window (fixedcrop.CROP) always contains the whole hindlimb. It is shrunk
4x (the model's training scale) and the network sees the whole window every
frame. Output videos show the whole corridor at a fixed framing.

Usage (DEEPLABCUT env):
    python track_fixed_window.py                      # all groups
    python track_fixed_window.py Gro_base_edited:20.mp4 heckbase_edited   # subset
    python track_fixed_window.py --model <DLC project> --out <folder>    # other model / output
Outputs per video in <group>/:  <stem>-labeled.mp4, <stem>-keypoints.csv
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fixedcrop import window, to_source, runner, predict, NAMES
from posttrack import clean

ROOT = Path.home() / 'Desktop/CorridorChamber-fourrats-2026-11-29/All_Videos'
VIEW = (640, 700, 3840, 1900)      # displayed region (full res) -> 1920x720 output
OUT_W, OUT_H = 1920, 720
PCUT = 0.4
COLORS = [(240, 40, 155), (230, 180, 5), (80, 235, 90), (35, 195, 250), (45, 60, 245)]  # BGR


# Max distance of each joint from the hip anchor (source px): 1.4 x the 99th
# percentile hip->joint distance in the hand labels (rats differ in size).
REACH = np.array([400, 310, 520, 590, 570])   # hip: loose, the anchor may sit off the hip in unusual postures


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, img = cap.read()
        if not ok:
            break
        assert img.shape[:2] == (2160, 3840), (path, img.shape)
        yield img
    cap.release()


def batched(run, imgs, batch=16):
    out, buf = [], []
    for im in imgs:
        buf.append(im)
        if len(buf) == batch:
            out.append(predict(run, buf)); buf = []
    if buf:
        out.append(predict(run, buf))
    return np.concatenate(out)


def smooth_anchor(hip):
    """Steady hip anchor from pass-1 hip guesses (even low-likelihood guesses sit on the
    rat's rear body). Likelihood-weighted running median over +-10 frames, then a
    Gaussian (sigma 3 frames) so the crop never jitters."""
    n = len(hip); w = np.clip(hip[:, 2], .05, 1)
    a = np.empty((n, 2))
    for i in range(n):
        s = slice(max(0, i - 10), i + 11)
        for k in range(2):
            v, ww = hip[s, k], w[s]; o = np.argsort(v); c = np.cumsum(ww[o])
            a[i, k] = v[o][np.searchsorted(c, c[-1] / 2)]
    for k in range(2):
        a[:, k] = cv2.GaussianBlur(a[:, k].reshape(-1, 1).astype(np.float64), (1, 0), sigmaX=0, sigmaY=3).ravel() if n > 1 else a[:, k]
    return a


# median (Hip - joint) offset in the hand labels, source px: Hip, Knee, Ankle, MTP, Toe
HIP_OFFSET = np.array([[0, 0], [-115, -66], [-7, -167], [-95, -196], [-185, -204]], float)


def anchor_from_pass1(p1):
    """Per-frame hip estimate, lightly smoothed (+-3 frames) so the crop is steady but
    keeps up with a fast-moving rat. If the hip itself is confidently found it is used
    directly; otherwise every confident joint votes (joint + its typical offset to the
    hip), robust to one outlier."""
    n = len(p1)
    cand = p1[:, :, :2] + HIP_OFFSET
    w = np.where(p1[:, :, 2] >= 0.5, p1[:, :, 2], 0)
    a = np.full((n, 2), np.nan)
    for i in range(n):
        if w[i].sum() == 0:
            continue
        if w[i, 0] > 0:                        # hip seen: trust it
            a[i] = cand[i, 0]
            continue
        med = np.median(cand[i, w[i] > 0], axis=0)
        keep = (w[i] > 0) & (np.linalg.norm(cand[i] - med, axis=1) < 250)
        if not keep.any():                     # candidates disagree: trust the most confident
            keep = w[i] == w[i].max()
        a[i] = np.average(cand[i, keep], axis=0, weights=w[i, keep])
    if np.isnan(a).all():                      # nothing confident: fall back to hip guesses
        return smooth_anchor(p1[:, 0])
    for k in range(2):
        s = pd.Series(a[:, k]).interpolate(limit_direction='both')
        s = s.rolling(7, center=True, min_periods=1).median()
        a[:, k] = cv2.GaussianBlur(s.to_numpy().reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=1.5).ravel() if n > 1 else s.to_numpy()
    return a


def track(run, path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS); cap.release()
    # pass 1: fixed window over the whole corridor -> where the rat's hindquarters are
    p1 = to_source(batched(run, (window(im) for im in frames(path))))
    anchor = anchor_from_pass1(p1)
    # pass 2: the model's training geometry (1024 px crop, hip at (512,410), shrunk 4x),
    # placed on the steady anchor
    xy = np.clip(np.round(anchor - [512, 410]), [0, 0], [3840 - 1024, 2160 - 1024]).astype(int)
    crops = (cv2.cvtColor(cv2.resize(im[y:y + 1024, x:x + 1024], (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
             for im, (x, y) in zip(frames(path), xy))
    p2 = batched(run, crops)
    p2[:, :, :2] = p2[:, :, :2] * 4 + xy[:, None, :]
    # QC: reject joints the leg cannot reach from the anchor
    far = np.linalg.norm(p2[:, :, :2] - anchor[:, None, :], axis=2) > REACH
    qc = np.where(p2[:, :, 2] < PCUT, 'low_likelihood', np.where(far, 'out_of_reach', 'ok'))
    return p2, qc, anchor, fps


def render(path, target, xy, src, fps):
    """Draw the CLEANED tracks (posttrack.clean). Measured, rescued and
    interpolated points are all model-based; nothing is invented."""
    x0, y0, x1, y1 = VIEW
    sx, sy = OUT_W / (x1 - x0), OUT_H / (y1 - y0)
    cap = cv2.VideoCapture(str(path))
    tmp = target.with_suffix('.partial.mp4')
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), fps, (OUT_W, OUT_H))
    assert wr.isOpened()
    for i, p in enumerate(xy):
        ok, img = cap.read(); assert ok
        fr = cv2.resize(img[y0:y1, x0:x1], (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        ok_j = np.isfinite(p).all(1)
        pts = np.round((np.nan_to_num(p) - [x0, y0]) * [sx, sy]).astype(int)
        for k in range(4):
            if ok_j[k] and ok_j[k + 1]:
                cv2.line(fr, tuple(pts[k]), tuple(pts[k + 1]), (40, 40, 40), 3, cv2.LINE_AA)
        for pt, c, good, s in zip(pts, COLORS, ok_j, src[i]):
            if good:
                cv2.drawMarker(fr, tuple(pt), c, cv2.MARKER_CROSS, 18, 3, cv2.LINE_AA)
        cv2.putText(fr, f'{path.parent.name}/{path.name}  frame {i}', (12, 30), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
        wr.write(fr)
    assert not cap.read()[0], f'{path}: video has more frames than the keypoints'
    cap.release(); wr.release()
    tmp.replace(target)


def keypoint_table(pose, qc, anchor, fps):
    d = {'frame': np.arange(len(pose)), 'time_s': np.arange(len(pose)) / fps,
         'anchor_x': anchor[:, 0].round(1), 'anchor_y': anchor[:, 1].round(1)}
    for j, n in enumerate(NAMES):
        d[f'{n}_x'], d[f'{n}_y'], d[f'{n}_likelihood'] = pose[:, j, 0].round(2), pose[:, j, 1].round(2), pose[:, j, 2].round(4)
        d[f'{n}_qc'] = qc[:, j]
    return pd.DataFrame(d)


def jobs(args):
    groups = sorted(p for p in ROOT.iterdir() if p.is_dir())
    vids = lambda g: sorted(f for f in g.glob('*.mp4') if not f.stem.lower().endswith('_labeled'))
    if not args:
        return [v for g in groups for v in vids(g)]
    out = []
    for a in args:
        g, _, name = a.partition(':')
        out += [ROOT / g / name] if name else vids(ROOT / g)
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('videos', nargs='*')
    ap.add_argument('--model', type=Path, default=None, help='DLC project folder (default: model/hindlimb-refit4)')
    ap.add_argument('--out', type=Path, default=HERE)
    ap.add_argument('--render-only', action='store_true', help='re-draw videos from existing *-keypoints.csv (no DLC)')
    a = ap.parse_args()
    OUT = a.out; OUT.mkdir(parents=True, exist_ok=True)
    run = None if a.render_only else runner(model=a.model)
    summary = []
    for path in jobs(a.videos):
        folder = OUT / path.parent.name; folder.mkdir(exist_ok=True)
        csv = folder / f'{path.stem}-keypoints.csv'
        if a.render_only:
            kp = pd.read_csv(csv); fps = 1 / kp.time_s.diff().median()
        else:
            pose, qc, anchor, fps = track(run, path)
            kp = keypoint_table(pose, qc, anchor, fps); kp.to_csv(csv, index=False)
        xy, src = clean(kp)
        render(path, folder / f'{path.stem}-labeled.mp4', xy, src, fps)
        good = kp[[f'{n}_qc' for n in NAMES]].to_numpy() == 'ok'
        shown = np.isfinite(xy).all(2)
        summary.append(dict(group=path.parent.name, video=path.name, frames=len(kp),
                            all_five_model_pct=round(100 * good.all(1).mean(), 1),
                            all_five_shown_pct=round(100 * shown.all(1).mean(), 1),
                            **{f'{n}_shown_pct': round(100 * shown[:, j].mean(), 1) for j, n in enumerate(NAMES)}))
        print('done', path.parent.name, path.name, summary[-1]['all_five_shown_pct'], flush=True)
    new = pd.DataFrame(summary)
    cov = OUT / 'coverage.csv'
    if cov.exists():
        old = pd.read_csv(cov)
        old = old[~old.set_index(['group', 'video']).index.isin(new.set_index(['group', 'video']).index)]
        new = pd.concat([old, new])
    new.sort_values(['group', 'video']).to_csv(cov, index=False)
