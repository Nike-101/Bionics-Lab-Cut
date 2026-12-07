"""Mark same-paw contacts frame by frame and save strides.csv.

  py mark_strides.py trials.csv [--strides strides.csv] [--rat heck] [--condition baseline]

For each interval in trials.csv the labelled video opens at the interval's start frame.
Step through it and mark every contact of the TRACKED paw (the paw with the HIP..TOE
markers) inside the interval:

  d / Right   next frame          a / Left   previous frame
  c           this frame is a contact of the tracked paw
  s           I could not see / skipped a contact here  (breaks the chain: the stride
              spanning it is NOT saved)
  u           undo the last mark   x   clear all marks of this interval
  n / Enter   save this interval and go to the next     p   previous interval
  q / Esc     save and quit

Each pair of successive contacts with no 's' between them becomes one row of
strides.csv (start_contact_frame, next_contact_frame). Both contacts must lie inside the
interval; the interval's own start/end are never treated as contacts. Every mark is also
written to contact_events.csv (provenance). If no strides are marked the file is written
with headers only. Frame numbers are DISPLAYED frames (the number printed on the video);
the decoded index is displayed - offset from adapt_coords.py's frame mapping.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_common import KEY, POINTS, read_trials, resolve, load_mapping, read_wide, draw_points

RIGHT, LEFT = {ord("d"), 2555904, 65363}, {ord("a"), 2424832, 65361}
COLS = KEY + ["start_contact_frame", "next_contact_frame"]


def strides_from(events):
    ev = sorted(events, key=lambda e: e[0]); out = []
    for (f1, t1), (f2, t2) in zip(ev, ev[1:]):
        if t1 == "contact" and t2 == "contact" and f2 > f1:
            out.append((f1, f2))
    return out


def main():
    from gait_common import require_gui; require_gui()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trials"); ap.add_argument("--strides", default=None)
    for k in ("rat", "condition", "session"):
        ap.add_argument(f"--{k}")
    a = ap.parse_args()
    tpath = Path(a.trials).resolve(); root = tpath.parent
    spath = Path(a.strides) if a.strides else root / "strides.csv"
    epath = spath.with_name("contact_events.csv")
    trials = read_trials(tpath)
    for k in ("rat", "condition", "session"):
        if getattr(a, k):
            trials = trials[trials[k] == getattr(a, k)]
    trials = trials[(trials.start_frame != "") & (trials.end_frame != "")].reset_index(drop=True)
    events = pd.read_csv(epath, dtype=str) if epath.exists() else pd.DataFrame(columns=KEY + ["frame", "event"])
    def ev_for(r):
        m = np.ones(len(events), bool)
        for k in KEY: m &= events[k].astype(str) == str(r[k])
        return [(int(f), e) for f, e in zip(events[m].frame, events[m].event)], m

    def save():
        rows = []
        for _, r in trials.iterrows():
            ev, _ = ev_for(r)
            rows += [{**{k: r[k] for k in KEY}, "start_contact_frame": s, "next_contact_frame": e} for s, e in strides_from(ev)]
        old = pd.read_csv(spath, dtype=str) if spath.exists() else pd.DataFrame(columns=COLS)
        if len(old):   # keep strides of intervals not shown in this session
            keys = set(tuple(str(r[k]) for k in KEY) for _, r in trials.iterrows())
            old = old[[tuple(str(r[k]) for k in KEY) not in keys for _, r in old.iterrows()]]
        pd.concat([old, pd.DataFrame(rows, columns=COLS)]).to_csv(spath, index=False)
        events.to_csv(epath, index=False)

    i = 0; win = "mark contacts"
    while 0 <= i < len(trials):
        r = trials.loc[i]; lo, hi = int(r.start_frame), int(r.end_frame)
        coords = resolve(root, r.coords); mp = load_mapping(coords)
        vpath = resolve(root, r.labeled_video or r.video); draw = not r.labeled_video
        wide = read_wide(coords) if (draw and coords and coords.exists()) else None
        cap = cv2.VideoCapture(str(vpath)); f = lo; action = None
        while action is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f - int(mp["offset"])); ok, img = cap.read()
            if not ok:
                img = np.zeros((720, 1280, 3), np.uint8)
            if wide is not None and f in wide.index:
                draw_points(img, {p: (wide.at[f, f"{p}_x"], wide.at[f, f"{p}_y"]) for p in POINTS}, radius=14)
            w = 1600; img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1]))) if img.shape[1] > w else img
            ev, _ = ev_for(r)
            here = [e for ff, e in ev if ff == f]
            st = strides_from(ev)
            lines = [f"{' / '.join(str(r[k]) for k in KEY)}   interval {lo}-{hi}   [{i + 1}/{len(trials)}]",
                     f"displayed frame {f}   (decoded {f - int(mp['offset'])}, mapping {mp['status']})" + (f"   MARK: {here}" if here else ""),
                     f"marks: {sorted(ev)}   strides: {st}",
                     "c contact  s skipped-contact  u undo  x clear  a/d step  n next  p prev  q quit"]
            for k, t in enumerate(lines):
                cv2.putText(img, t, (10, img.shape[0] - 14 - 26 * (len(lines) - 1 - k)), 0, .62, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(img, t, (10, img.shape[0] - 14 - 26 * (len(lines) - 1 - k)), 0, .62, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(win, img); k = cv2.waitKeyEx(0)
            ids = {kk: r[kk] for kk in KEY}
            if k in RIGHT: f = min(hi, f + 1)
            elif k in LEFT: f = max(lo, f - 1)
            elif k in (ord("c"), ord("s")):
                _, m = ev_for(r)
                events = events[~(m & (events.frame.astype(int) == f))]
                events = pd.concat([events, pd.DataFrame([{**ids, "frame": f, "event": "contact" if k == ord("c") else "skipped"}])], ignore_index=True)
            elif k == ord("u") and ev:
                _, m = ev_for(r); idx = events[m].index[-1]; events = events.drop(idx)
            elif k == ord("x"):
                _, m = ev_for(r); events = events[~m]
            elif k in (ord("n"), 13): action = +1
            elif k == ord("p"): action = -1
            elif k in (ord("q"), 27): action = 0
        cap.release(); save()
        if action == 0:
            break
        i += action
    cv2.destroyAllWindows(); save()
    print("saved", spath, "and", epath)


if __name__ == "__main__":
    main()
