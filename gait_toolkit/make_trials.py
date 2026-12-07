"""Create / edit trials.csv.

  py make_trials.py                       # pick a recordings folder, then edit the table
  py make_trials.py --folder D:\\rats     # same, without the folder dialog
  py make_trials.py --edit trials.csv     # reopen an existing trials.csv in the editor

One row per selected walking interval. The scan adds one row per video, with
`session` defaulting to the video's folder path relative to the chosen folder (so two
videos called 1.mp4 in different folders stay distinct) and `trial` to the file name.
rat / condition / start_frame / end_frame are left blank: you fill them in - nothing is
guessed. Use "Add interval" to add a second, non-overlapping interval of the same video
(it copies the row with interval+1). "Preview video" opens a frame-stepping viewer so you
can read the frame number printed on the labelled video.

Paths are written relative to trials.csv. `video` is the original recording; if the
tracker's labelled MP4 is a separate file put it in `labeled_video`; put the tracker's raw
coordinate export in `tracker_export` and run adapt_coords.py to fill `coords`.
"""
import argparse, os, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_common import TRIAL_COLS, EXTRA_COLS, read_trials, resolve

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
COLS = TRIAL_COLS + EXTRA_COLS


def scan(folder, out_csv):
    folder, root = Path(folder).resolve(), Path(out_csv).resolve().parent
    rows = []
    for v in sorted(p for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXT):
        rel_dir = v.parent.relative_to(folder).as_posix() or "."
        rows.append(dict(rat="", condition="", session=rel_dir, trial=v.stem, interval="1",
                         video=os.path.relpath(v, root), coords="", start_frame="", end_frame="",
                         acquisition_fps="", mm_per_px="", labeled_video="", tracker_export=""))
    return pd.DataFrame(rows, columns=COLS)


def editor(df, path):
    import tkinter as tk
    from tkinter import ttk, messagebox
    root = tk.Tk(); root.title(f"trials.csv - {path}")
    tree = ttk.Treeview(root, columns=COLS, show="headings", height=25)
    for c in COLS:
        tree.heading(c, text=c); tree.column(c, width=110 if c not in ("video", "coords", "labeled_video", "tracker_export") else 220)
    def refresh():
        tree.delete(*tree.get_children())
        for i, r in df.iterrows():
            tree.insert("", "end", iid=str(i), values=[r[c] for c in COLS])
    def edit(event):
        item, col = tree.identify_row(event.y), tree.identify_column(event.x)
        if not item or not col:
            return
        ci = int(col[1:]) - 1; x, y, w, h = tree.bbox(item, col)
        e = tk.Entry(tree); e.insert(0, df.at[int(item), COLS[ci]]); e.place(x=x, y=y, width=w, height=h); e.focus()
        def done(_=None):
            df.at[int(item), COLS[ci]] = e.get().strip(); e.destroy(); refresh()
        e.bind("<Return>", done); e.bind("<FocusOut>", done)
    def add_interval():
        sel = tree.selection()
        if not sel:
            return
        r = df.loc[int(sel[0])].copy()
        same = df[(df.session == r.session) & (df.trial == r.trial) & (df.video == r.video)]
        r["interval"] = str(max(int(x) for x in same.interval if str(x).isdigit()) + 1)
        r["start_frame"] = r["end_frame"] = ""
        df.loc[len(df)] = r; refresh()
    def delete():
        for s in tree.selection():
            df.drop(index=int(s), inplace=True)
        df.reset_index(drop=True, inplace=True); refresh()
    def preview():
        sel = tree.selection()
        if not sel:
            return
        r = df.loc[int(sel[0])]
        v = resolve(Path(path).resolve().parent, r.labeled_video or r.video)
        os.system(f'"{sys.executable}" "{Path(__file__).with_name("frame_viewer.py")}" "{v}"')
    def save():
        problems = check(df)
        df.to_csv(path, index=False)
        messagebox.showinfo("Saved", f"Saved {len(df)} rows to {path}" + ("\n\nStill to fix:\n" + "\n".join(problems[:15]) if problems else ""))
    bar = tk.Frame(root)
    for text, fn in [("Add interval", add_interval), ("Delete row", delete), ("Preview video", preview), ("Save", save)]:
        tk.Button(bar, text=text, command=fn).pack(side="left", padx=4, pady=4)
    tk.Label(bar, text="Double-click a cell to edit. condition = baseline or stimulation. Frames are the numbers printed on the video (inclusive).").pack(side="left")
    bar.pack(fill="x"); tree.pack(fill="both", expand=True); tree.bind("<Double-1>", edit)
    refresh(); root.mainloop()


def check(df):
    out = []
    for i, r in df.iterrows():
        tag = f"row {i + 2} ({r.session}/{r.trial} int {r.interval})"
        for c in ["rat", "condition", "session", "trial", "interval", "start_frame", "end_frame"]:
            if not str(r[c]).strip():
                out.append(f"{tag}: {c} is blank")
        if r.condition and r.condition.lower() not in ("baseline", "stimulation"):
            out.append(f"{tag}: condition must be baseline or stimulation")
        if str(r.start_frame).isdigit() and str(r.end_frame).isdigit() and int(r.end_frame) < int(r.start_frame):
            out.append(f"{tag}: end_frame < start_frame")
    for (s, t, v), g in df.groupby(["session", "trial", "video"]):
        iv = sorted((int(a), int(b)) for a, b in zip(g.start_frame, g.end_frame) if str(a).isdigit() and str(b).isdigit())
        if any(iv[k][1] >= iv[k + 1][0] for k in range(len(iv) - 1)):
            out.append(f"{s}/{t}: intervals overlap")
    if df.duplicated(["rat", "condition", "session", "trial", "interval"]).any():
        out.append("duplicate rat/condition/session/trial/interval rows")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder"); ap.add_argument("--out", default="trials.csv"); ap.add_argument("--edit")
    ap.add_argument("--no-gui", action="store_true", help="only write the CSV")
    a = ap.parse_args()
    if a.edit:
        df, path = read_trials(a.edit)[COLS], a.edit
    else:
        folder = a.folder
        if not folder:
            import tkinter as tk
            from tkinter import filedialog
            tk.Tk().withdraw(); folder = filedialog.askdirectory(title="Folder containing the recordings")
        if not folder:
            sys.exit("no folder chosen")
        path = a.out
        if Path(path).exists():
            sys.exit(f"{path} exists - use --edit {path}, or --out another name")
        df = scan(folder, path); df.to_csv(path, index=False)
        print(f"wrote {len(df)} rows to {path}")
    if not a.no_gui:
        editor(df, path)
