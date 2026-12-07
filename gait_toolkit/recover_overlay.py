"""Recover marker centres from a labelled MP4 when the tracker's coordinate export is missing.

  py recover_overlay.py labeled.mp4 --out coords\\session\\trial.csv --start 10 --end 30
         [--mask x0,y0,x1,y1 ...] [--to-original sx,sy,ox,oy]

Use only when no coordinate export exists. Points read off a rendered overlay are an
approximation of the tracker's coordinates (marker drawing size, video compression and any
crop/scale applied when the labelled video was rendered all limit accuracy), so every point
is tagged with its origin and the coordinate space is written to <out>.json.

How it works, per frame (displayed frame numbers; decoded index = displayed - offset):
  1-5        choose the marker to place: 1 HIP 2 KNEE 3 ANKLE 4 MTP 5 TOE
  left click place the chosen marker. The click is refined to the centre of the drawn
             marker: pixels within 20 px whose colour matches the clicked pixel are
             averaged (masked areas - legend, frame counter - are ignored)
             -> source 'overlay_recovery'. Hold Shift while clicking to keep the exact
             click position -> source 'manual_correction'.
  t          propagate all markers from the previous frame: each marker's appearance in the
             previous frame is template-matched within 40 px, then refined as above
             (source 'overlay_recovery'). Check them, re-click any that are wrong.
  x          clear the chosen marker on this frame (saved as blank = missing/ambiguous)
  d / Right  next frame     a / Left  previous frame     w  save now     q / Esc save+quit
The skeleton (HIP-KNEE-ANKLE-MTP-TOE) is drawn between recovered points so a misplaced
marker is easy to spot. Unplaced markers are saved BLANK, never zero.

--mask      rectangles (labelled-video px) to ignore, e.g. a legend. The top 50 px (frame
            counter) are always masked.
--to-original  convert labelled-video px to original-image px: x = X/sx + ox, y = Y/sy + oy
            (for this lab's renderer: --to-original 0.6,0.6,640,700). Without it the saved
            coordinates are in labelled-video px, and <out>.json says so.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_common import POINTS, BGR

RIGHT, LEFT = {ord("d"), 2555904, 65363}, {ord("a"), 2424832, 65361}


def refine(img, x, y, mask, r=20):
    h, w = img.shape[:2]; x0, x1, y0, y1 = max(0, x - r), min(w, x + r + 1), max(0, y - r), min(h, y + r + 1)
    patch = img[y0:y1, x0:x1].astype(int); ref = img[y, x].astype(int)
    m = (np.abs(patch - ref).sum(2) < 60) & (mask[y0:y1, x0:x1] == 0)
    if m.sum() < 4:
        return float(x), float(y)
    ys, xs = np.nonzero(m)
    return float(xs.mean() + x0), float(ys.mean() + y0)


def main():
    from gait_common import require_gui; require_gui()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, required=True); ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--offset", type=int, default=0, help="displayed = decoded + offset")
    ap.add_argument("--mask", nargs="*", default=[]); ap.add_argument("--to-original")
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.video); ok, first = cap.read(); H, W = first.shape[:2]
    mask = np.zeros((H, W), np.uint8); mask[:50] = 1
    for m in a.mask:
        x0, y0, x1, y1 = map(int, m.split(",")); mask[y0:y1, x0:x1] = 1
    cols = ["frame"] + [f"{p}_{c}" for p in POINTS for c in ("x", "y")] + [f"{p}_source" for p in POINTS]
    if out.exists():
        d = pd.read_csv(out, dtype={f"{p}_source": str for p in POINTS}).set_index("frame")
    else:
        d = pd.DataFrame(index=pd.Index(range(a.start, a.end + 1), name="frame"), columns=cols[1:])
    d = d.reindex(range(min(a.start, d.index.min()), max(a.end, d.index.max()) + 1))
    state = {"f": a.start, "p": 0, "shift": False}
    win = "recover overlay"; cv2.namedWindow(win)
    frame_img = {}

    def get(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - a.offset); ok, img = cap.read()
        return img if ok else np.zeros((H, W, 3), np.uint8)

    def place(px, py, exact):
        f, p = state["f"], POINTS[state["p"]]; img = frame_img[f]
        x, y = (float(px), float(py)) if exact else refine(img, px, py, mask)
        d.loc[f, [f"{p}_x", f"{p}_y", f"{p}_source"]] = [x, y, "manual_correction" if exact else "overlay_recovery"]

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            place(x, y, bool(flags & cv2.EVENT_FLAG_SHIFTKEY)); show()
    cv2.setMouseCallback(win, on_mouse)

    def show():
        f = state["f"]; img = frame_img[f].copy()
        pts = []
        for p in POINTS:
            x, y = d.at[f, f"{p}_x"], d.at[f, f"{p}_y"]
            pts.append((int(float(x)), int(float(y))) if pd.notna(x) and pd.notna(y) else None)
        for q1, q2 in zip(pts, pts[1:]):
            if q1 and q2:
                cv2.line(img, q1, q2, (255, 255, 255), 1, cv2.LINE_AA)
        for p, q in zip(POINTS, pts):
            if q:
                cv2.circle(img, q, 11, BGR[p], 2, cv2.LINE_AA); cv2.putText(img, p, (q[0] + 12, q[1] - 8), 0, .5, BGR[p], 1)
        img[mask > 0] = (img[mask > 0] * .5).astype(np.uint8)
        t = f"displayed {f} [{a.start}-{a.end}]  placing: {POINTS[state['p']]} (1-5)  click/shift-click  t propagate  x clear  a/d  w save  q quit"
        cv2.putText(img, t, (10, H - 14), 0, .6, (0, 0, 0), 4); cv2.putText(img, t, (10, H - 14), 0, .6, (0, 255, 255), 1)
        cv2.imshow(win, img)

    def propagate():
        f = state["f"]; prev = f - 1
        if prev not in frame_img:
            frame_img[prev] = get(prev)
        for p in POINTS:
            x, y = d.at[prev, f"{p}_x"] if prev in d.index else np.nan, d.at[prev, f"{p}_y"] if prev in d.index else np.nan
            if pd.isna(x):
                continue
            x, y = int(float(x)), int(float(y)); s = 12
            tmpl = frame_img[prev][max(0, y - s):y + s + 1, max(0, x - s):x + s + 1]
            y0, x0 = max(0, y - 40 - s), max(0, x - 40 - s)
            area = frame_img[f][y0:y + 40 + s + 1, x0:x + 40 + s + 1]
            if tmpl.size == 0 or area.shape[0] < tmpl.shape[0] or area.shape[1] < tmpl.shape[1]:
                continue
            res = cv2.matchTemplate(area, tmpl, cv2.TM_SQDIFF_NORMED); _, _, loc, _ = cv2.minMaxLoc(res)
            cx, cy = loc[0] + x0 + tmpl.shape[1] // 2, loc[1] + y0 + tmpl.shape[0] // 2
            rx, ry = refine(frame_img[f], cx, cy, mask)
            d.loc[f, [f"{p}_x", f"{p}_y", f"{p}_source"]] = [rx, ry, "overlay_recovery"]

    def save():
        o = d.reset_index()
        if a.to_original:
            sx, sy, ox, oy = map(float, a.to_original.split(","))
            for p in POINTS:
                o[f"{p}_x"] = pd.to_numeric(o[f"{p}_x"]) / sx + ox; o[f"{p}_y"] = pd.to_numeric(o[f"{p}_y"]) / sy + oy
        o.to_csv(out, index=False)
        Path(str(out) + ".json").write_text(json.dumps(dict(
            source_video=str(Path(a.video).resolve()), coord_space="original image px" if a.to_original else "labelled-video px",
            to_original=a.to_original, offset=a.offset, masks=["top 50 px"] + a.mask,
            note="Recovered from a rendered overlay: approximate marker centres, not the tracker's exact output."), indent=1))

    while True:
        f = state["f"]
        if f not in frame_img:
            frame_img[f] = get(f)
        show(); k = cv2.waitKeyEx(0)
        if k in RIGHT: state["f"] = min(a.end, f + 1)
        elif k in LEFT: state["f"] = max(a.start, f - 1)
        elif ord("1") <= k <= ord("5"): state["p"] = k - ord("1")
        elif k == ord("x"): d.loc[f, [f"{POINTS[state['p']]}_{c}" for c in ("x", "y", "source")]] = [np.nan, np.nan, ""]
        elif k == ord("t"): propagate()
        elif k == ord("w"): save()
        elif k in (ord("q"), 27): save(); break
    cv2.destroyAllWindows(); print("saved", out)


if __name__ == "__main__":
    main()
