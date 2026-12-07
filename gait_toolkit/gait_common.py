"""Shared helpers for the gait toolkit (no analysis maths here: see gait_analysis.py)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

POINTS = ["HIP", "KNEE", "ANKLE", "MTP", "TOE"]
KEY = ["rat", "condition", "session", "trial", "interval"]
TRIAL_COLS = KEY + ["video", "coords", "start_frame", "end_frame", "acquisition_fps", "mm_per_px"]
# Optional extra manifest columns (ignored by gait_analysis.py):
#   labeled_video  - the tracker's labelled MP4 with the printed frame counter (viewers use it)
#   tracker_export - the tracker's raw coordinate export (adapt_coords.py reads it)
EXTRA_COLS = ["labeled_video", "tracker_export"]
BGR = {"HIP": (168, 54, 113), "KNEE": (181, 122, 21), "ANKLE": (104, 132, 21),
       "MTP": (0, 138, 209), "TOE": (69, 50, 192)}


RAT_COLORS = {"Alia": "#1f77b4", "Ekko": "#ff7f0e", "Gro": "#2ca02c", "heck": "#d62728", "Linglong": "#9467bd"}
_EXTRA = ["#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def rat_color(name, order=()):
    """One fixed colour per rat in every figure (unknown rats get the next spare colour)."""
    if name in RAT_COLORS:
        return RAT_COLORS[name]
    extra = [r for r in sorted(order, key=str.lower) if r not in RAT_COLORS]
    return _EXTRA[extra.index(name) % len(_EXTRA)] if name in extra else "#555555"


def read_trials(path):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in TRIAL_COLS + EXTRA_COLS:
        if c not in t:
            t[c] = ""
    return t


def resolve(root, p):
    """Paths in trials.csv may be relative to trials.csv."""
    if not str(p).strip():
        return None
    p = Path(p)
    return p if p.is_absolute() else (Path(root) / p)


def mapping_path(coords_path):
    return Path(str(coords_path) + ".frame_mapping.json")


def load_mapping(coords_path):
    """displayed_frame = decoded_index + offset (written by adapt_coords.py). Default offset 0
    with status 'unverified' if adapt_coords.py has not checked it."""
    m = mapping_path(coords_path) if coords_path else None
    if m and m.exists():
        return json.loads(m.read_text())
    return {"offset": 0, "status": "unverified"}


def read_wide(path):
    d = pd.read_csv(path)
    return d.set_index("frame", drop=False)


def draw_points(img, pts, scale=1.0, shift=(0, 0), radius=9, hollow=True):
    """pts: {POINT: (x, y)} in original image px; draws onto img (BGR)."""
    import cv2
    for p in POINTS:
        if p not in pts:
            continue
        x, y = pts[p]
        if x is None or not np.isfinite(x) or not np.isfinite(y):
            continue
        c = (int((x - shift[0]) * scale), int((y - shift[1]) * scale))
        cv2.circle(img, c, radius, BGR[p], 2 if hollow else -1, cv2.LINE_AA)
        cv2.putText(img, p, (c[0] + radius + 2, c[1] - radius), 0, .5, BGR[p], 1, cv2.LINE_AA)
    return img


def require_gui():
    """The viewers need OpenCV with window support (package opencv-python, not
    opencv-python-headless). Fail early with a clear message instead of a cv2.error."""
    import cv2
    info = cv2.getBuildInformation()
    if "Win32 UI:                    YES" not in info and "GTK" not in info and "Cocoa" not in info:
        raise SystemExit(
            "This Python's OpenCV cannot open windows (headless build). "
            "Use a Python with opencv-python installed (py -m pip install opencv-python). "
            r"On this lab PC: %USERPROFILE%\gems_motion_venv\Scripts\python.exe")
