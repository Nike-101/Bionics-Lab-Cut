"""Turn raw per-frame keypoints into clean, continuous, smooth tracks.

Used by both the video renderer and the joint-angle script, so what you see in
the video is exactly what the angles are computed from.

Every output point carries a source label:
  measured       model point accepted by QC (likelihood >= 0.4, within leg reach)
  rescued        low-likelihood model point (>= 0.15) kept ONLY because it lies within
                 50 px of the line between accepted points of the same joint <= 4
                 frames before and after (i.e. it continues a confident track)
  interpolated   short gap (<= 5 frames) bridged linearly between accepted points
  No smoothing by default: a 7-frame filter lagged the foot by up to ~95 px during
  fast swing (Alia trial_5 frames 6-9). smooth=True is still available.
  (blank)        nothing trustworthy -> left empty, never guessed
"""
import numpy as np, pandas as pd

NAMES = ['Hip', 'Knee', 'Ankle', 'MTP', 'Toe']
# hand-label segment lengths (4K px), percentiles 1 / 50 / 99: Hip-Knee, Knee-Ankle, Ankle-MTP, MTP-Toe
SEG_P1 = np.array([91, 117, 67, 55]); SEG_P50 = np.array([143, 161, 93, 82]); SEG_P99 = np.array([223, 219, 124, 112])
SEG_LO, SEG_HI = 0.6 * SEG_P1, 1.4 * SEG_P99
REACH = np.array([400, 310, 520, 590, 570])
MAX_GAP = np.array([5, 5, 5, 5, 5])
SOURCES = np.array(['', 'measured', 'rescued', 'interpolated'])


def _segment_check(xy, ok, lk, lo, hi):
    for i in range(len(xy)):
        while True:
            L = np.linalg.norm(np.diff(xy[i], axis=0), axis=1)
            bad = ok[i, :-1] & ok[i, 1:] & ((L < lo) | (L > hi))
            if not bad.any():
                break
            k = int(np.argmax(bad))
            ok[i, k if lk[i, k] < lk[i, k + 1] else k + 1] = False


def _fill(v, max_gap):
    s = pd.Series(v)
    out = s.interpolate(limit_area='inside').to_numpy().copy()  # writable under pandas 3
    isn = s.isna().to_numpy(); run = np.cumsum(~isn)
    gap = pd.Series(isn).groupby(run).transform('sum').to_numpy()
    out[isn & (gap > max_gap)] = np.nan
    return out


def clean(kp, pcut=0.4, smooth=False, rescue=True, max_gap=MAX_GAP):
    """kp: DataFrame from *-keypoints.csv. Returns (xy (n,5,2), source (n,5) str)."""
    n = len(kp)
    xy = np.stack([kp[[f'{b}_x', f'{b}_y']].to_numpy(float) for b in NAMES], 1)
    lk = np.stack([kp[f'{b}_likelihood'].to_numpy(float) for b in NAMES], 1)
    anchor = kp[['anchor_x', 'anchor_y']].to_numpy(float)
    finite = np.isfinite(xy).all(2)
    near = np.linalg.norm(xy - anchor[:, None], axis=2) <= REACH
    src = np.where((lk >= pcut) & near & finite, 1, 0)
    ok = src > 0
    _segment_check(xy, ok, lk, SEG_LO, SEG_HI)
    src[~ok] = 0
    if rescue:
        cand = (lk >= 0.15) & near & finite & ~ok
        for j in range(5):
            good = np.flatnonzero(src[:, j] == 1)
            for i in np.flatnonzero(cand[:, j]):
                before, after = good[good < i], good[good > i]
                if len(before) and len(after) and i - before[-1] <= 4 and after[0] - i <= 4:
                    a, b = before[-1], after[0]
                    pred = xy[a, j] + (xy[b, j] - xy[a, j]) * (i - a) / (b - a)
                    if np.linalg.norm(xy[i, j] - pred) <= 50:
                        src[i, j] = 2
        ok = src > 0
        _segment_check(xy, ok, lk, SEG_LO, SEG_HI)
        src[~ok] = 0
    ok = src > 0
    out = np.where(ok[..., None], xy, np.nan)
    # interpolate short gaps
    for j in range(5):
        for d in range(2):
            out[:, j, d] = _fill(out[:, j, d], max_gap[j])
    src[(src == 0) & np.isfinite(out).all(2)] = 3
    # smooth each continuous run
    if smooth:
        from scipy.signal import savgol_filter
        for j in range(5):
            good = np.isfinite(out[:, j, 0])
            idx = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
            for a, b in zip(idx[::2], idx[1::2]):
                w = min(7, (b - a) // 2 * 2 - 1)
                if w >= 5:
                    out[a:b, j] = savgol_filter(out[a:b, j], w, 2, axis=0)
    return out, SOURCES[src]
