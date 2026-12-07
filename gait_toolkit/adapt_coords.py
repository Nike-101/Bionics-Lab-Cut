"""Convert the tracker's coordinate export into the wide CSV that gait_analysis.py reads,
verify the printed frame counter, and make a QC montage.

  py adapt_coords.py trials.csv [--corrections manual_corrections.csv]

For every trials.csv row with a `tracker_export`:
  1. Reads the export (CSV). Column names are matched case-insensitively:
     frame | <POINT>_x, <POINT>_y | optional <POINT>_likelihood or <POINT>_confidence,
     optional time_s. POINT = HIP KNEE ANKLE MTP TOE (so Hip_x and HIP_x both work).
     If the export has the custom tracker's QC columns (<Point>_qc, anchor_x/anchor_y),
     the points are reproduced exactly as the labelled video draws them
     (tracker_display_rules.clean: accepted points + short gap fills; never smoothed).
     Any other point the tracker did not accept is left BLANK - never zero.
  2. Writes coords/<session>/<trial>.csv with columns
        frame (displayed frame number), decoded_index, HIP_x ... TOE_y,
        <POINT>_confidence (tracker likelihood, if the export has one),
        <POINT>_source  = tracker | tracker_gapfill | manual_correction | (blank)
     and fills the `coords` column of trials.csv (a backup trials.csv.bak is kept).
     The raw export is never modified.
  3. Frame mapping: displayed_frame = decoded_index + offset. For the labelled videos made
     by this lab's tracker the printed text is re-drawn and compared with the video at the
     start, middle and end of every interval (and at +-1 frame), so the offset is measured,
     not assumed. For other trackers the counter crops are put in the montage for a visual
     check and the mapping is marked 'visual_check_required'. If the printed counter does
     not increase by one per decoded frame (e.g. it resets), the row is flagged: split the
     recording into separately named sessions/trials before analysis.
  4. qc/<session>_<trial>_int<k>.jpg: labelled frame + original frame with the exported
     points overlaid, for start / middle / end of the interval.
"""
import argparse, json, re, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_common import POINTS, read_trials, resolve, mapping_path, draw_points


def find(cols, *names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    return None


def convert(export, corrections=None, key=None):
    raw = pd.read_csv(export)
    fcol = find(raw.columns, "frame")
    frames = raw[fcol].astype(int).to_numpy() if fcol else np.arange(len(raw))
    out = pd.DataFrame({"frame": frames})
    custom = all(find(raw.columns, f"{p}_qc") for p in POINTS) and find(raw.columns, "anchor_x")
    if custom:
        from tracker_display_rules import clean, NAMES
        xy, src = clean(raw)
        for j, p in enumerate(POINTS):
            out[f"{p}_x"], out[f"{p}_y"] = xy[:, j, 0], xy[:, j, 1]
            out[f"{p}_source"] = np.select([src[:, j] == "measured", src[:, j] == "rescued", src[:, j] == "interpolated"],
                                           ["tracker", "tracker", "tracker_gapfill"], "")
    else:
        for p in POINTS:
            cx, cy = find(raw.columns, f"{p}_x"), find(raw.columns, f"{p}_y")
            if not cx or not cy:
                raise ValueError(f"{export}: no {p}_x / {p}_y columns")
            x, y = pd.to_numeric(raw[cx], errors="coerce"), pd.to_numeric(raw[cy], errors="coerce")
            bad = x.isna() | y.isna()
            out[f"{p}_x"], out[f"{p}_y"] = x.where(~bad), y.where(~bad)
            out[f"{p}_source"] = np.where(bad, "", "tracker")
    for p in POINTS:
        cc = find(raw.columns, f"{p}_likelihood", f"{p}_confidence")
        if cc:
            out[f"{p}_confidence"] = pd.to_numeric(raw[cc], errors="coerce")
    tc = find(raw.columns, "time_s")
    if tc and not custom:   # the custom tracker's time_s is playback time, not acquisition time
        out["time_s"] = raw[tc]
    if corrections is not None and key is not None:
        c = corrections[(corrections.group == key[0]) & (corrections.video == key[1])]
        for _, r in c.iterrows():
            i = out.index[out.frame == int(r.frame)]
            p = str(r.joint).upper()
            out.loc[i, [f"{p}_x", f"{p}_y", f"{p}_source"]] = [float(r.new_x), float(r.new_y), "manual_correction"]
    return out, custom


def counter_mask(img):
    reg = img[0:48, 0:min(img.shape[1], 1100)]
    return (reg.min(2) > 225).astype(np.uint8)


def check_counter(labeled, displayed, text_fn, offset=0):
    """Return (best_offset, iou_at_offset0, ious) by comparing the printed text with a re-drawn
    template for displayed frame number at decoded index displayed-offset (+-1)."""
    cap = cv2.VideoCapture(str(labeled)); res = {}
    tmpl = np.zeros((48, 1100, 3), np.uint8)
    cv2.putText(tmpl, text_fn(displayed), (12, 30), 0, .8, (255, 255, 255), 2, cv2.LINE_AA)
    t = counter_mask(tmpl)
    for d in (-1, 0, 1):
        idx = displayed - offset + d
        if idx < 0:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, img = cap.read()
        if not ok:
            continue
        m = counter_mask(img)[:, :t.shape[1]]
        res[d] = float((m & t[:, :m.shape[1]]).sum() / max(1, (m | t[:, :m.shape[1]]).sum()))
    cap.release()
    return res


def montage(row, root, coords, offset, out):
    video = resolve(root, row.video); labeled = resolve(root, row.labeled_video) if row.labeled_video else None
    a, b = int(row.start_frame), int(row.end_frame); tiles = []
    for disp in (a, (a + b) // 2, b):
        idx = disp - offset; parts = []
        for src, is_lab in ((labeled, True), (video, False)):
            if src is None:
                continue
            cap = cv2.VideoCapture(str(src)); cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, img = cap.read(); cap.release()
            if not ok:
                continue
            if is_lab:
                img = cv2.resize(img, (960, int(960 * img.shape[0] / img.shape[1])))
            else:
                r = coords.set_index("frame").loc[disp]
                pts = {p: (r[f"{p}_x"], r[f"{p}_y"]) for p in POINTS}
                xs = [v[0] for v in pts.values() if np.isfinite(v[0])]; ys = [v[1] for v in pts.values() if np.isfinite(v[1])]
                cx, cy = (np.mean(xs), np.mean(ys)) if xs else (img.shape[1] / 2, img.shape[0] / 2)
                x0 = int(np.clip(cx - 450, 0, img.shape[1] - 900)); y0 = int(np.clip(cy - 300, 0, img.shape[0] - 600))
                img = draw_points(img[y0:y0 + 600, x0:x0 + 900].copy(), pts, 1.0, (x0, y0), radius=12)
                cv2.putText(img, "exported coords on original video", (8, 590), 0, .6, (0, 255, 255), 2)
            h = 540; img = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))
            parts.append(img)
        if parts:
            strip = np.hstack(parts)
            cv2.putText(strip, f"displayed {disp}  decoded {idx}", (8, h - 12), 0, .8, (0, 255, 255), 2)
            tiles.append(strip)
    if tiles:
        w = max(t.shape[1] for t in tiles)
        cv2.imwrite(str(out), np.vstack([np.pad(t, ((0, 0), (0, w - t.shape[1]), (0, 0))) for t in tiles]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_") or "x"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials"); ap.add_argument("--corrections", help="manual_corrections.csv from the tracker (optional)")
    a = ap.parse_args()
    tpath = Path(a.trials).resolve(); root = tpath.parent
    trials = read_trials(tpath); corr = pd.read_csv(a.corrections) if a.corrections else None
    shutil.copy(tpath, str(tpath) + ".bak")
    (root / "qc").mkdir(exist_ok=True); report = []
    done = {}
    for i, row in trials.iterrows():
        if not row.tracker_export:
            continue
        exp = resolve(root, row.tracker_export)
        dest = root / "coords" / safe(row.session) / f"{safe(row.trial)}.csv"
        if exp not in done:
            vid = resolve(root, row.video)
            out, custom = convert(exp, corr, (vid.parent.name, vid.name))
            dest.parent.mkdir(parents=True, exist_ok=True)
            out["decoded_index"] = np.arange(len(out))   # export rows are in decoded order
            out.to_csv(dest, index=False)
            done[exp] = (dest, out, custom)
        dest, out, custom = done[exp]
        trials.at[i, "coords"] = str(dest.relative_to(root)).replace("\\", "/")
        # ---- frame mapping check
        a0, b0 = int(row.start_frame), int(row.end_frame); checks = []; offset = 0
        if not (out.frame.diff().dropna() == 1).all():
            status = "counter_not_monotonic_split_required"
        elif custom and row.labeled_video:
            vid = resolve(root, row.video)
            text = lambda n: f"{vid.parent.name}/{vid.name}  frame {n}"
            for disp in (a0, (a0 + b0) // 2, b0):
                r = check_counter(resolve(root, row.labeled_video), disp, text)
                checks.append(dict(displayed=disp, decoded=disp, iou_same=round(r.get(0, 0), 3),
                                   iou_minus1=round(r.get(-1, 0), 3), iou_plus1=round(r.get(1, 0), 3)))
            good = all(c["iou_same"] > .8 and c["iou_same"] > max(c["iou_minus1"], c["iou_plus1"]) for c in checks)
            status = "verified" if good else "MISMATCH_check_qc"
        else:
            status = "visual_check_required"
        mp = dict(offset=offset, status=status, checks=checks, rule="displayed_frame = decoded_index + offset")
        mapping_path(dest).write_text(json.dumps(mp, indent=1))
        qcfile = root / "qc" / f"{safe(row.session)}_{safe(row.trial)}_int{safe(row.interval)}.jpg"
        montage(row, root, out, offset, qcfile)
        sel = out[(out.frame >= a0) & (out.frame <= b0)]
        report.append(dict(**{k: row[k] for k in ["rat", "condition", "session", "trial", "interval"]},
                           start_frame=a0, end_frame=b0, n_frames=len(sel), mapping=status,
                           **{f"{p}_blank": int(sel[f"{p}_x"].isna().sum()) for p in POINTS},
                           **{f"{p}_gapfill": int((sel[f"{p}_source"] == "tracker_gapfill").sum()) for p in POINTS},
                           manual=int((sel[[f"{p}_source" for p in POINTS]] == "manual_correction").sum().sum()),
                           qc=str(qcfile.relative_to(root))))
        print(f"{row.session}/{row.trial} int {row.interval}: {status}", flush=True)
    trials.to_csv(tpath, index=False)
    pd.DataFrame(report).to_csv(root / "frame_mapping_report.csv", index=False)
    print("wrote", root / "frame_mapping_report.csv")
