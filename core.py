"""Bionics Lab Cut: storage layout, timestamp parsing, conversion, rendering, review helpers.

Data layout (settings.data_root):
  <experiment>/<subject>/profile.json
  <experiment>/<subject>/Baseline/<recording>/  and  .../Stim/<recording>/
      raw/                  the uploaded MJPEG (or other video) and timestamps file, never changed
      video.mp4             converted video, one MP4 frame per source frame (H.264, browser playable)
      frames.csv            frame number, decoded index, raw timestamp, time_s (from the timestamps file)
      numbered.mp4          video with the frame number and time printed on every frame
      keypoints.csv         DeepLabCut output of the v5 tracker (raw, before cleanup)
      corrections.csv       the user's review corrections (set / remove a marker on one frame)
      labeled.mp4           markers drawn from the cleaned + corrected points
      status.json           pipeline stage, numbers, errors
  <experiment>/<subject>/ranges.csv        analysis frame ranges
  <experiment>/<subject>/analysis/<run>/   per-subject analysis runs
  <experiment>/_overview/<run>/            all-subject analysis runs
"""
import csv, json, re, shutil, subprocess, sys, threading, time
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, cv2

APP = Path(__file__).resolve().parent
WHA = APP.parent
DEFAULTS = {
    "data_root": str(Path.home() / "Documents" / "BionicsLabCut_Data"),
    "dlc_python": str(Path.home() / "miniconda3" / "envs" / "DEEPLABCUT" / "python.exe"),
    "cuda_torch_dir": "",                                  # optional: folder with a CUDA build of PyTorch
    "model": str(APP / "model" / "hindlimb-refit4"),       # the hind-limb model shipped in this repository
    "tracker_dir": str(APP / "tracker"),
    "toolkit_dir": str(APP / "gait_toolkit"),
    "first_frame_number": 0,
    "default_fps": 30,
    "port": 8765,
}
CONDS = {"Baseline": "baseline", "Stim": "stimulation"}
NAMES = ["Hip", "Knee", "Ankle", "MTP", "Toe"]
POINTS = [n.upper() for n in NAMES]
COLORS = [(240, 40, 155), (230, 180, 5), (80, 235, 90), (35, 195, 250), (45, 60, 245)]  # BGR, as the v5 videos
VIEW = (640, 700, 3840, 1900)      # region shown in labelled videos (4K source px)


def px_scale(d):
    """This recording's pixels per 4K pixel (1 for 3840x2160, 0.4 for 1536x864). The tracker's
    cleanup limits and the review thresholds are in 4K px and are scaled with it."""
    w = status(d).get("width") or video_meta(Path(d) / "video.mp4")["w"]
    return float(w) / 3840.0


def view_for(d):
    s = px_scale(d)
    return tuple(int(round(v * s)) for v in VIEW)
VIDEO_EXT = {".mjpeg", ".mjpg", ".mjp", ".avi", ".mp4", ".mov", ".mkv"}
_lock = threading.RLock()


def settings():
    f = APP / "settings.json"
    s = dict(DEFAULTS)
    if f.exists():
        s.update(json.loads(f.read_text(encoding="utf-8")))
    else:
        f.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
    return s


def root():
    r = Path(settings()["data_root"]); r.mkdir(parents=True, exist_ok=True)
    return r


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def safe_name(s):
    s = re.sub(r"[^\w.\- ]+", "_", str(s)).strip(" .")
    if not s:
        raise ValueError("empty name")
    return s


def inside(base, p):
    base, p = Path(base).resolve(), Path(p).resolve()
    if base != p and base not in p.parents:
        raise ValueError("path outside the data folder")
    return p


# ------------------------------------------------------------------ profiles
def exp_dir(exp):
    return inside(root(), root() / safe_name(exp))


def subj_dir(exp, sub):
    return inside(root(), exp_dir(exp) / safe_name(sub))


def rec_dir(exp, sub, cond, rec):
    if cond not in CONDS:
        raise ValueError(f"condition must be one of {list(CONDS)}")
    return inside(root(), subj_dir(exp, sub) / cond / safe_name(rec))


def experiments():
    return sorted([p.name for p in root().iterdir() if p.is_dir() and not p.name.startswith("_")], key=str.lower)


def subjects(exp):
    d = exp_dir(exp)
    return sorted([p.name for p in d.iterdir() if (p / "profile.json").exists()], key=str.lower) if d.exists() else []


def move_to_deleted(d):
    """'Delete' an experiment or subject: move its folder to <data_root>/_deleted/<time>_<name>.
    Nothing is erased, so it can be restored by moving the folder back; empty _deleted to free space."""
    d = Path(d)
    if not d.is_dir() or d == root():
        raise ValueError(f"{d.name} not found")
    READER.forget_under(d)
    tag = d.relative_to(root()).as_posix().replace("/", "__")
    dest = root() / "_deleted" / f"{datetime.now():%Y%m%d_%H%M%S}_{tag}"
    dest.parent.mkdir(exist_ok=True)
    shutil.move(str(d), str(dest))
    return dest


def create_experiment(name):
    d = exp_dir(name); d.mkdir(parents=True, exist_ok=True)
    return d.name


def create_subject(exp, name):
    d = subj_dir(exp, name)
    if (d / "profile.json").exists():
        raise ValueError(f"subject {d.name} already exists")
    for c in CONDS:
        (d / c).mkdir(parents=True, exist_ok=True)
    prof = {"name": d.name, "experiment": exp_dir(exp).name, "created": datetime.now().isoformat(timespec="seconds")}
    (d / "profile.json").write_text(json.dumps(prof, indent=2), encoding="utf-8")
    return prof


def recordings(exp, sub):
    out = {}
    for c in CONDS:
        d = subj_dir(exp, sub) / c
        out[c] = [rec_info(p) for p in sorted(d.iterdir(), key=lambda p: natural(p.name))] if d.exists() else []
    return out


def natural(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def status(d):
    f = Path(d) / "status.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"stage": "new"}


def set_status(d, **kw):
    with _lock:
        s = status(d); s.update(kw); s["updated"] = datetime.now().isoformat(timespec="seconds")
        (Path(d) / "status.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
        return s


def log(d, msg):
    with open(Path(d) / "log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")


def rec_info(d):
    s = status(d)
    files = {k: (d / f).exists() for k, f in (("video", "video.mp4"), ("numbered", "numbered.mp4"),
                                              ("keypoints", "keypoints.csv"), ("labeled", "labeled.mp4"))}
    raw = d / "raw"
    s.update(name=d.name, files=files, raw=sorted(p.name for p in raw.iterdir()) if raw.exists() else [],
             corrections=len(read_corrections(d)), rel=d.relative_to(root()).as_posix())
    return s


# ------------------------------------------------------------------ timestamps
def parse_timestamps(path):
    """Return (time_s from the first frame, raw values, info). Accepts one timestamp per line,
    CSV/TSV with a header (picks the time column, not a frame-number column), mkvmerge
    'timecode format v2' (ms), numbers in s / ms / us / ns (unit from the column name or the
    frame interval), or date-time strings."""
    lines = [l.strip() for l in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    if not lines:
        raise ValueError("timestamps file is empty")
    delim = next((d for d in (",", "\t", ";") if d in lines[0]), None)
    split = (lambda l: [x.strip().strip('"') for x in l.split(delim)]) if delim else (lambda l: l.split() if len(l.split()) > 1 and not _is_dt(l) else [l])
    rows = [split(l) for l in lines]
    header = None
    if any(re.search(r"[A-Za-z]", x) and not _is_num(x) and not _is_dt(x) for x in rows[0]):
        header, rows = rows[0], rows[1:]
    ncol = max(len(r) for r in rows)
    header = header or [f"col{i}" for i in range(ncol)]
    df = pd.DataFrame([r + [""] * (ncol - len(r)) for r in rows], columns=(header + [f"col{i}" for i in range(len(header), ncol)])[:ncol])
    cands = []
    for c in df.columns:
        num = pd.to_numeric(df[c], errors="coerce")
        name = str(c).lower()
        if num.notna().mean() > .98:
            v = num.to_numpy(float); d = np.diff(v[np.isfinite(v)])
            if len(d) == 0 or np.all(d <= 0):
                continue
            step1 = np.allclose(d, np.round(d)) and np.median(d) == 1
            score = (3 if re.search(r"time|stamp|pts|sec|ms|us|ns|clock", name) else 0) - (3 if re.search(r"frame|index|idx|count|num", name) else 0) - (2 if step1 else 0)
            cands.append((score, c, "num", v))
        else:
            dt = pd.to_datetime(df[c], errors="coerce")
            if dt.notna().mean() > .98:
                cands.append((2, c, "dt", (dt - dt.iloc[0]).dt.total_seconds().to_numpy()))
    if not cands:
        raise ValueError("no increasing time column found in the timestamps file")
    score, col, kind, v = max(cands, key=lambda t: t[0])
    if kind == "dt":
        t, unit = v, "datetime"
    else:
        name = str(col).lower(); dmed = float(np.median(np.diff(v)))
        if re.search(r"(^|[^a-z])ns|nano", name):
            unit = "ns"
        elif re.search(r"(^|[^a-z])(us|µs)|micro", name):
            unit = "us"
        elif re.search(r"(^|[^a-z])ms|milli", name) or lines[0:1] and "timecode format" in Path(path).read_text(errors="ignore")[:200].lower():
            unit = "ms"
        elif re.search(r"(^|[^a-z])(s|sec|secs|seconds)($|[^a-z])", name):
            unit = "s"
        else:
            unit = "s" if dmed < 1 else "ms" if dmed < 1e3 else "us" if dmed < 1e6 else "ns"
        t = (v - v[0]) * {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}[unit]
    dt = np.diff(t)
    med = float(np.median(dt)) if len(dt) else np.nan
    info = dict(column=str(col), unit=unit, n=int(len(t)), fps=round(1 / med, 3) if med > 0 else None,
                duration_s=round(float(t[-1]), 4), dropped_frames_est=int(np.sum(np.round(dt / med) - 1)) if med > 0 else 0,
                max_gap_ms=round(float(dt.max()) * 1000, 2) if len(dt) else None)
    if np.any(dt <= 0):
        raise ValueError("timestamps do not increase on every frame")
    return t, v, info


def _is_num(x):
    try:
        float(x); return True
    except ValueError:
        return False


def _is_dt(x):
    return bool(re.match(r"^\d{4}-\d{2}-\d{2}[ T]\d", x)) or bool(re.match(r"^\d{1,2}:\d{2}:\d{2}", x))


# ------------------------------------------------------------------ video writing
# ------------------------------------------------------------------ GPU
_GPU = {}


def gpu_info():
    """Name of the NVIDIA GPU, or None (cached)."""
    if "name" not in _GPU:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                               timeout=10, creationflags=_NOWIN)
            _GPU["name"] = r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            _GPU["name"] = None
    return _GPU["name"] if settings().get("use_gpu", True) else None


def nvenc_ok():
    """True if ffmpeg can encode H.264 on the NVIDIA GPU (tested once)."""
    if "nvenc" not in _GPU:
        ok = False
        if gpu_info():
            r = subprocess.run([ffmpeg(), "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=640x480:d=0.2",
                                "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True, creationflags=_NOWIN)
            ok = r.returncode == 0
        _GPU["nvenc"] = ok
    return _GPU["nvenc"] and settings().get("use_gpu", True)


def enc_args(quality=20):
    """H.264 encoder arguments: NVIDIA NVENC on the GPU, libx264 on the CPU as fallback."""
    if nvenc_ok():
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", str(quality), "-b:v", "0",
                "-g", "15", "-bf", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(quality), "-g", "15", "-pix_fmt", "yuv420p"]


def cuda_torch_dir():
    """Folder holding the CUDA build of PyTorch that the labelling worker loads in front of the DeepLabCut
    environment's CPU build (the environment itself is not changed)."""
    d = settings().get("cuda_torch_dir")
    return d if gpu_info() and d and (Path(d) / "torch").exists() else None


def dec_args():
    return ["-hwaccel", "cuda"] if gpu_info() else []


class FFReader:
    """Decodes a video to BGR frames through ffmpeg, on the GPU (CUDA/NVDEC) when available."""
    def __init__(self, path, gpu=True):
        m = video_meta(path); self.w, self.h = m["w"], m["h"]
        self.p = subprocess.Popen([ffmpeg(), "-loglevel", "error", *(dec_args() if gpu else []), "-i", str(path),
                                   "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NOWIN)

    def __iter__(self):
        n = self.w * self.h * 3
        while True:
            buf = self.p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3).copy()
        self.p.stdout.close(); self.p.wait()


class FFWriter:
    """Writes BGR frames to a browser-playable H.264 MP4 through ffmpeg (NVENC on the GPU when available)."""
    def __init__(self, path, w, h, fps, crf=20):
        self.path = Path(path); self.tmp = self.path.with_name(self.path.stem + ".partial.mp4")
        self.p = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                   "-r", f"{fps:.6f}", "-i", "-", *enc_args(crf), "-movflags", "+faststart", str(self.tmp)],
                                  stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NOWIN)

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close(); err = self.p.stderr.read().decode(errors="replace"); self.p.wait()
        if self.p.returncode:
            raise RuntimeError("ffmpeg failed: " + err[-500:])
        self.tmp.replace(self.path)


_NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def video_meta(path):
    c = cv2.VideoCapture(str(path))
    m = dict(fps=c.get(cv2.CAP_PROP_FPS), n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)), w=int(c.get(3)), h=int(c.get(4)))
    c.release(); return m


def find_raw(d):
    raw = Path(d) / "raw"
    vids = [p for p in raw.iterdir() if p.suffix.lower() in VIDEO_EXT] if raw.exists() else []
    ts = [p for p in raw.iterdir() if p.suffix.lower() not in VIDEO_EXT] if raw.exists() else []
    return (vids[0] if vids else None), (ts[0] if ts else None)


def convert(d, progress=lambda f, m="": None):
    """Raw recording -> video.mp4 (1 output frame per source frame) + frames.csv."""
    d = Path(d); src, tsf = find_raw(d)
    if src is None:
        raise ValueError("no video uploaded")
    s = settings(); base = int(s["first_frame_number"])
    if tsf is not None:
        t, rawv, info = parse_timestamps(tsf); fps = info["fps"]
    else:
        t = rawv = None; fps = float(status(d).get("fps_override") or s["default_fps"]); info = {"note": "no timestamps file: constant frame rate assumed", "fps": fps}
    set_status(d, stage="converting", timestamps=info, error=None)
    log(d, f"convert {src.name} fps={fps} timestamps={info}")
    out = d / "video.partial.mp4"
    expect = len(t) if t is not None else None

    def run(gpu):
        cmd = [ffmpeg(), "-y", "-nostats", "-loglevel", "error", "-progress", "pipe:1", *(dec_args() if gpu else [])]
        if src.suffix.lower() in {".mjpeg", ".mjpg", ".mjp"}:
            cmd += ["-f", "mjpeg", "-framerate", f"{fps:.6f}"]
        enc = enc_args(17) if gpu else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", "15", "-pix_fmt", "yuv420p"]
        cmd += ["-i", str(src), "-map", "0:v:0", "-vf", f"setpts=N/({fps:.6f}*TB)", "-fps_mode", "cfr", "-r", f"{fps:.6f}",
                *enc, "-movflags", "+faststart", "-an", str(out)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=_NOWIN | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        tag = " on the GPU" if gpu else " on the CPU"
        try:
            for line in p.stdout:
                if line.startswith("frame=") and expect:
                    progress(min(.99, int(line.split("=")[1]) / expect), "converting frame " + line.split("=")[1].strip() + tag)
        except BaseException:                       # the job was stopped (e.g. its recording is being deleted)
            p.kill(); p.wait()
            raise
        err = p.stderr.read(); p.wait()
        return p.returncode, err

    use_gpu = bool(gpu_info())
    rc, err = run(use_gpu)
    if rc and use_gpu:
        log(d, "GPU conversion failed, retrying on the CPU: " + err[-300:])
        use_gpu = False
        rc, err = run(False)
    if rc:
        raise RuntimeError("ffmpeg could not convert the video: " + err[-600:])
    log(d, "converted on the " + ("GPU (CUDA decode + NVENC)" if use_gpu else "CPU"))
    out.replace(d / "video.mp4")
    m = video_meta(d / "video.mp4")
    warn = []
    if t is not None and m["n"] != len(t):
        warn.append(f"video has {m['n']} frames but the timestamps file has {len(t)} rows; times are matched by order for the first {min(m['n'], len(t))} frames")
    n = m["n"]
    fr = pd.DataFrame({"frame": np.arange(n) + base, "decoded_index": np.arange(n)})
    if t is not None:
        k = min(n, len(t)); fr["timestamp_raw"] = np.r_[rawv[:k], [np.nan] * (n - k)]; fr["time_s"] = np.r_[t[:k], [np.nan] * (n - k)]
    else:
        fr["timestamp_raw"] = np.nan; fr["time_s"] = np.arange(n) / fps
    fr.to_csv(d / "frames.csv", index=False)
    log(d, f"video.mp4: {n} frames {m['w']}x{m['h']}; {'; '.join(warn)}")
    return set_status(d, stage="converted", n_frames=n, fps=fps, width=m["w"], height=m["h"], warnings=warn)


def frames_table(d):
    f = Path(d) / "frames.csv"
    return pd.read_csv(f) if f.exists() else None


def _label(img, text, org, scale, th=2):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    cv2.rectangle(img, (x - 8, y - h - 10), (x + w + 8, y + b + 6), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th, cv2.LINE_AA)


def render_numbered(d, progress=lambda f, m="": None):
    """numbered.mp4: the whole frame (1920 px wide) with the frame number and time printed."""
    d = Path(d); m = video_meta(d / "video.mp4"); fr = frames_table(d)
    W = 1920; H = int(round(m["h"] * W / m["w"] / 2)) * 2
    wr = FFWriter(d / "numbered.mp4", W, H, m["fps"] or 30)
    i = 0
    for img in FFReader(d / "video.mp4"):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        _label(img, f"frame {int(fr.frame.iloc[i]) if i < len(fr) else i}", (24, 64), 1.8, 4)
        if i < len(fr) and np.isfinite(fr.time_s.iloc[i]):
            _label(img, f"t = {fr.time_s.iloc[i]:.3f} s", (24, 130), 1.0, 2)
        _label(img, d.name, (W - 24 - cv2.getTextSize(d.name, 0, .8, 2)[0][0], 50), .8)
        wr.write(img); i += 1
        if i % 10 == 0:
            progress(i / max(m["n"], 1), f"numbering frame {i}")
    wr.close()
    log(d, f"numbered.mp4 written ({i} frames, encoder {'NVENC (GPU)' if nvenc_ok() else 'libx264 (CPU)'})")
    return set_status(d, numbered=True)


# ------------------------------------------------------------------ points, corrections
def toolkit():
    p = settings()["toolkit_dir"]
    if p not in sys.path:
        sys.path.insert(0, p)


def read_corrections(d):
    f = Path(d) / "corrections.csv"
    if not f.exists():
        return pd.DataFrame(columns=["frame", "joint", "action", "x", "y", "option", "when"])
    return pd.read_csv(f)


def points(d):
    """(xy (n,5,2) 4K px, source (n,5)) = tracker cleanup exactly as the v5 videos, then the
    user's corrections. Sources: measured | rescued | interpolated | corrected | '' (none)."""
    toolkit()
    from tracker_display_rules import clean
    kp = pd.read_csv(Path(d) / "keypoints.csv")
    s = px_scale(d)
    if s != 1:     # clean() uses 4K-px reach limits: run it in 4K px, return this video's px
        k4 = kp.copy()
        cols = [c for c in kp.columns if c.endswith(("_x", "_y"))]
        k4[cols] = k4[cols] / s
        xy, src = clean(k4); xy = xy * s
    else:
        xy, src = clean(kp)
    src = src.astype(object)
    base = int(settings()["first_frame_number"])
    for r in read_corrections(d).itertuples():
        i = int(r.frame) - base; j = NAMES.index(r.joint)
        if not 0 <= i < len(xy):
            continue
        if r.action == "set":
            xy[i, j] = [r.x, r.y]; src[i, j] = "corrected"
        elif r.action == "remove":
            xy[i, j] = np.nan; src[i, j] = "removed"
    return xy, src, kp


def flags(xy, src, kp, scale=1.0):
    """Frames worth a look: a joint missing, only gap-filled, low tracker confidence or a sudden jump."""
    n = len(xy); out = []
    lk = np.stack([kp[f"{b}_likelihood"].to_numpy(float) for b in NAMES], 1)
    # glitch = a point out of line with the frames either side (fast but smooth swing is not flagged)
    # Measured relative to the neighbouring joints, so the whole foot accelerating at lift-off
    # or touchdown is not flagged; a single misplaced joint is out of line with BOTH neighbours.
    dev = np.full((n, 5), np.nan)
    if n >= 3:
        per = []
        for k in range(5):
            rel = []
            for m in (k - 1, k + 1):
                if 0 <= m < 5:
                    r = xy[:, k] - xy[:, m]
                    rel.append(np.linalg.norm(r[1:-1] - (r[:-2] + r[2:]) / 2, axis=1))
            per.append(np.nanmin(np.vstack(rel), axis=0) if len(rel) == 2 else rel[0])
        dev[1:-1] = np.column_stack(per)
    lim = []
    for j in range(5):
        v = dev[:, j][np.isfinite(dev[:, j])]
        med = np.median(v) if len(v) else 0; mad = np.median(np.abs(v - med)) if len(v) else 0
        lim.append(max(60.0 * scale, med + 6 * 1.4826 * mad))
    for i in range(n):
        iss = []
        for j, nm in enumerate(NAMES):
            s = src[i, j]
            if s in ("", "removed"):
                iss.append(f"{nm} missing")
            elif s == "interpolated":
                iss.append(f"{nm} gap-filled")
            elif s == "rescued":
                iss.append(f"{nm} low confidence ({lk[i, j]:.2f})")
            if s not in ("", "removed", "corrected") and np.isfinite(dev[i, j]) and dev[i, j] > lim[j]:
                iss.append(f"{nm} out of line with its neighbours ({dev[i, j]:.0f} px)")
        if iss:
            sev = 2 if any("missing" in x or "out of line" in x for x in iss) else 1
            out.append(dict(i=i, issues=iss, severity=sev))
    return out


def candidates(d, i, joint):
    """Numbered options for one joint on one frame (4K px), like the review rounds: the model's own
    guess, interpolation between accepted neighbours, previous / next frame, and the position
    implied by the neighbouring joints' typical offset in this video."""
    xy, src, kp = points(d); j = NAMES.index(joint); n = len(xy); tol = 12 * px_scale(d)
    good = np.isin(src[:, j], ["measured", "rescued", "corrected"])
    opts = []
    rx, ry, rl = kp[f"{joint}_x"].iloc[i], kp[f"{joint}_y"].iloc[i], kp[f"{joint}_likelihood"].iloc[i]
    if np.isfinite(rx) and np.isfinite(ry):
        opts.append(dict(x=rx, y=ry, why=f"model's own guess (confidence {rl:.2f})"))
    b = np.flatnonzero(good[:i]); a = np.flatnonzero(good[i + 1:]) + i + 1
    if len(b) and len(a) and a[0] - b[-1] <= 12:
        p, q = b[-1], a[0]
        opts.append(dict(x=xy[p, j, 0] + (xy[q, j, 0] - xy[p, j, 0]) * (i - p) / (q - p),
                         y=xy[p, j, 1] + (xy[q, j, 1] - xy[p, j, 1]) * (i - p) / (q - p),
                         why=f"in line between frames {p + _base()} and {q + _base()}"))
    for k, lab in ((i - 1, "previous"), (i + 1, "next")):
        if 0 <= k < n and np.isfinite(xy[k, j]).all():
            opts.append(dict(x=xy[k, j, 0], y=xy[k, j, 1], why=f"same place as the {lab} frame ({k + _base()})"))
    for k in (j - 1, j + 1):
        if 0 <= k < 5 and np.isfinite(xy[i, k]).all():
            both = good & np.isin(src[:, k], ["measured", "rescued", "corrected"])
            if both.sum() >= 5:
                off = np.median(xy[both, j] - xy[both, k], axis=0)
                opts.append(dict(x=xy[i, k, 0] + off[0], y=xy[i, k, 1] + off[1], why=f"usual offset from the {NAMES[k]} in this video"))
    keep = [dict(x=xy[i, j, 0], y=xy[i, j, 1])] if np.isfinite(xy[i, j]).all() else []   # skip options on the current marker
    n_cur = len(keep)
    for o in opts:
        if all(np.hypot(o["x"] - k["x"], o["y"] - k["y"]) > tol for k in keep):
            keep.append(o)
    cur = xy[i, j]
    return dict(current=None if not np.isfinite(cur).all() else dict(x=float(cur[0]), y=float(cur[1]), source=src[i, j]),
                options=[dict(n=k + 1, x=round(float(o["x"]), 1), y=round(float(o["y"]), 1), why=o["why"]) for k, o in enumerate(keep[n_cur:])])


def _base():
    return int(settings()["first_frame_number"])


def correct(d, frame, joint, action, x=None, y=None, option=""):
    if joint not in NAMES:
        raise ValueError("unknown joint")
    c = read_corrections(d)
    c = c[~((c.frame == int(frame)) & (c.joint == joint))]
    if action in ("set", "remove"):
        c = pd.concat([c, pd.DataFrame([dict(frame=int(frame), joint=joint, action=action, x=x, y=y, option=option,
                                             when=datetime.now().isoformat(timespec="seconds"))])], ignore_index=True)
    elif action != "undo":
        raise ValueError("action must be set, remove or undo")
    c.sort_values(["frame", "joint"]).to_csv(Path(d) / "corrections.csv", index=False)
    set_status(d, labeled_stale=True)
    log(d, f"correction frame {frame} {joint} {action} {x} {y} {option}")


def draw_markers(img, pts, src, scale=1.0, shift=(0, 0)):
    ok = np.isfinite(pts).all(1)
    p = np.round((np.nan_to_num(pts) - shift) * scale).astype(int)
    for k in range(4):
        if ok[k] and ok[k + 1]:
            cv2.line(img, tuple(p[k]), tuple(p[k + 1]), (40, 40, 40), 3, cv2.LINE_AA)
    for k in range(5):
        if ok[k]:
            cv2.drawMarker(img, tuple(p[k]), COLORS[k], cv2.MARKER_CROSS, 18, 3, cv2.LINE_AA)
            if src[k] == "corrected":
                cv2.circle(img, tuple(p[k]), 13, (255, 255, 255), 2, cv2.LINE_AA)


def render_labeled(d, progress=lambda f, m="": None):
    """labeled.mp4: corridor view (1920x720) with the cleaned + corrected markers and the frame number."""
    d = Path(d); xy, src, _ = points(d); fr = frames_table(d); m = video_meta(d / "video.mp4")
    x0, y0, x1, y1 = view_for(d); W, H = 1920, 720
    wr = FFWriter(d / "labeled.mp4", W, H, m["fps"] or 30)
    for i, img in enumerate(FFReader(d / "video.mp4")):
        if i >= len(xy):
            break
        f = cv2.resize(img[y0:y1, x0:x1], (W, H), interpolation=cv2.INTER_AREA)
        draw_markers(f, xy[i], src[i], W / (x1 - x0), (x0, y0))
        _label(f, f"frame {int(fr.frame.iloc[i])}", (16, 44), 1.1, 3)
        if np.isfinite(fr.time_s.iloc[i]):
            _label(f, f"t = {fr.time_s.iloc[i]:.3f} s", (16, 92), .7)
        for k, nm in enumerate(NAMES):
            cv2.putText(f, nm, (W - 110, 34 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, .75, COLORS[k], 2, cv2.LINE_AA)
        wr.write(f)
        if i % 10 == 0:
            progress(i / len(xy), f"drawing markers, frame {i}")
    wr.close()
    shown = np.isfinite(xy).all(2)
    cov = {nm: round(100 * shown[:, k].mean(), 1) for k, nm in enumerate(NAMES)}
    log(d, f"labeled.mp4 written; coverage {cov}")
    return set_status(d, stage="labelled" if status(d).get("stage") != "reviewed" else "reviewed",
                      coverage=cov, all_five_pct=round(100 * shown.all(1).mean(), 1), labeled_stale=False)


# ------------------------------------------------------------------ frame images for the review page
class FrameReader:
    """Open videos for the review page. Each video has its own lock, so several review windows
    (or recordings) are served side by side instead of one after another."""
    def __init__(self):
        self.caps, self.lock, self.locks = {}, threading.Lock(), {}

    def get(self, path, i):
        path = str(path)
        with self.lock:
            vl = self.locks.setdefault(path, threading.Lock())
        with vl:
            with self.lock:
                cap, last = self.caps.pop(path, (None, -2))
            if cap is None:
                cap = cv2.VideoCapture(path)
            if i != last + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, img = cap.read()
            with self.lock:
                self.caps[path] = (cap, i if ok else -2)
                while len(self.caps) > 8:
                    k = next(k for k in self.caps if k != path); old = self.caps.pop(k)[0]
                    if not self.locks.get(k, threading.Lock()).locked():
                        old.release()
        if not ok:
            raise ValueError(f"frame {i} not readable")
        return img

    def forget_under(self, folder):
        f = str(Path(folder))
        with self.lock:
            for k in [k for k in self.caps if k.startswith(f)]:
                self.caps.pop(k)[0].release()

    def forget(self, path):
        with self.lock:
            c = self.caps.pop(str(path), None)
            if c:
                c[0].release()


READER = FrameReader()


def frame_jpeg(d, i, region, width):
    img = READER.get(Path(d) / "video.mp4", i)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in region]
    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(w, x1), min(h, y1)
    sub = img[y0:y1, x0:x1]
    width = int(min(width, 2400)); hh = max(1, int(round(sub.shape[0] * width / max(sub.shape[1], 1))))
    sub = cv2.resize(sub, (width, hh), interpolation=cv2.INTER_AREA if width < sub.shape[1] else cv2.INTER_LINEAR)
    return cv2.imencode(".jpg", sub, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), (x0, y0, x1, y1)


# ------------------------------------------------------------------ analysis
RANGE_COLS = ["condition", "recording", "interval", "start_frame", "end_frame", "include"]


def read_ranges(exp, sub):
    f = subj_dir(exp, sub) / "ranges.csv"
    return pd.read_csv(f, dtype=str, keep_default_na=False) if f.exists() else pd.DataFrame(columns=RANGE_COLS)


def save_ranges(exp, sub, rows):
    df = pd.DataFrame(rows, columns=RANGE_COLS).fillna("")
    for r in df.itertuples():
        if str(r.include).lower() in ("1", "true", "yes") and (r.start_frame or r.end_frame):
            a, b = int(r.start_frame), int(r.end_frame)
            if b <= a:
                raise ValueError(f"{r.condition}/{r.recording}: end frame must be after start frame")
    df.to_csv(subj_dir(exp, sub) / "ranges.csv", index=False)
    return df


def write_coords(d, out):
    xy, src, kp = points(d); fr = frames_table(d)
    o = pd.DataFrame({"frame": fr.frame.to_numpy()[:len(xy)], "decoded_index": np.arange(len(xy))})
    o["time_s"] = fr.time_s.to_numpy()[:len(xy)]
    for j, p in enumerate(POINTS):
        o[f"{p}_x"], o[f"{p}_y"] = xy[:, j, 0].round(2), xy[:, j, 1].round(2)
        o[f"{p}_source"] = pd.Series(src[:, j]).map({"measured": "tracker", "rescued": "tracker", "interpolated": "tracker_gapfill",
                                                     "corrected": "manual_correction"}).fillna("").to_numpy()
        o[f"{p}_confidence"] = kp[f"{NAMES[j]}_likelihood"].to_numpy()[:len(xy)]
    Path(out).parent.mkdir(parents=True, exist_ok=True); o.to_csv(out, index=False)


def build_manifest(pairs, folder, only=None):
    """pairs: [(experiment, subject)] -> trials.csv + coords/ in folder. Returns (n rows, problems).
    only=(condition, recording) restricts it to one video."""
    rows, problems = [], []
    for exp, sub in pairs:
        rg = read_ranges(exp, sub)
        for r in rg.itertuples():
            if str(r.include).lower() not in ("1", "true", "yes") or not r.start_frame or not r.end_frame:
                continue
            if only and (r.condition, r.recording) != tuple(only):
                continue
            d = rec_dir(exp, sub, r.condition, r.recording)
            if not (d / "keypoints.csv").exists():
                problems.append(f"{sub} {r.condition}/{r.recording}: not labelled yet"); continue
            rel = f"coords/{safe_name(sub)}/{r.condition}/{d.name}.csv"
            if not (Path(folder) / rel).exists():
                write_coords(d, Path(folder) / rel)
            rows.append(dict(rat=sub, condition=CONDS[r.condition], session=f"{sub}_{r.condition}", trial=d.name,
                             interval=r.interval or "1", video=str(d / "video.mp4"), coords=rel,
                             start_frame=int(r.start_frame), end_frame=int(r.end_frame), acquisition_fps="", mm_per_px="",
                             labeled_video=str(d / "labeled.mp4")))
    pd.DataFrame(rows, columns=["rat", "condition", "session", "trial", "interval", "video", "coords", "start_frame", "end_frame",
                                "acquisition_fps", "mm_per_px", "labeled_video"]).to_csv(Path(folder) / "trials.csv", index=False)
    return len(rows), problems


def run_analysis(pairs, folder, progress=lambda f, m="": None, only=None):
    """only=(condition, recording): analyse just that video's ranges (else all of them)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    scope = f"{only[0]} / {only[1]}" if only else "all videos"
    (folder / "scope.txt").write_text(scope, encoding="utf-8")
    (folder / "running.flag").write_text("running", encoding="utf-8")
    try:
        return _run_analysis(pairs, folder, progress, only, scope)
    except Exception as e:
        (folder / "error.txt").write_text(str(e), encoding="utf-8"); raise
    finally:
        (folder / "running.flag").unlink(missing_ok=True)


def _run_analysis(pairs, folder, progress, only=None, scope="all videos"):
    n, problems = build_manifest(pairs, folder, only)
    if n == 0:
        raise ValueError("no frame ranges to analyse" + ("; " + "; ".join(problems) if problems else ""))
    tk = Path(settings()["toolkit_dir"]); py = sys.executable
    logf = open(folder / "analysis_log.txt", "w", encoding="utf-8")

    def step(frac, msg, *args):
        progress(frac, msg); logf.write(f"\n### {msg}\n"); logf.flush()
        r = subprocess.run([py, *map(str, args)], cwd=folder, stdout=logf, stderr=subprocess.STDOUT, creationflags=_NOWIN)
        if r.returncode:
            raise RuntimeError(f"{msg} failed - see analysis_log.txt")

    step(.05, "frame-based analysis (gait_analysis.py)", tk / "gait_analysis.py", "trials.csv", "--out", "results")
    run = max((folder / "results").iterdir(), key=lambda p: p.stat().st_mtime)
    step(.4, "0-100 % curves", tk / "interval_normalized.py", "trials.csv", "--out", run)
    rats = pd.read_csv(folder / "trials.csv").groupby("rat").condition.nunique()
    if (rats == 2).any():      # these figures compare Baseline with Stim
        step(.6, "step-by-step figures", tk / "make_stepwise.py", run)
        step(.8, "ankle and MTP figures", tk / "make_ankle_mtp_focus.py", run)
    else:
        note = ("Baseline vs Stim figures skipped: no subject has frame ranges in both Baseline and Stim yet. "
                "The frame-based results and 0-100 % curves above are complete.")
        logf.write("\n### " + note + "\n"); problems.append(note)
    if (rats == 2).sum() >= 2:
        step(.9, "rat-level statistics", tk / "gait_stats.py", run)
    logf.close()
    meta = dict(created=datetime.now().isoformat(timespec="seconds"), intervals=n, problems=problems, scope=scope,
                subjects=sorted({s for _, s in pairs}), run=run.relative_to(folder).as_posix())
    (folder / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def list_runs(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.iterdir(), reverse=True):
        scope = (p / "scope.txt").read_text(encoding="utf-8") if (p / "scope.txt").exists() else ""
        if (p / "run.json").exists():
            m = json.loads((p / "run.json").read_text(encoding="utf-8")); m["id"] = p.name
            run = p / m["run"]
            m["figures"] = [f.relative_to(root()).as_posix() for f in _figures(run)]
            m["tables"] = [f.relative_to(root()).as_posix() for f in _tables(run)]
            m["folder"] = p.relative_to(root()).as_posix(); m.setdefault("scope", scope)
            out.append(m)
        elif (p / "running.flag").exists():
            out.append(dict(id=p.name, running=True, scope=scope, folder=p.relative_to(root()).as_posix()))
        elif p.is_dir():
            err = (p / "error.txt").read_text(encoding="utf-8") if (p / "error.txt").exists() else "the run did not finish"
            out.append(dict(id=p.name, failed=True, error=err, scope=scope, folder=p.relative_to(root()).as_posix()))
    return out


FIG_ORDER = ["stepwise/all_rats.png", "stepwise/all_rats_change_table.png", "interval_normalized/rat_comparison_angles.png",
             "stepwise/ankle_mtp_change_table.png", "stepwise/ankle_mtp_curves.png", "interval_normalized/interval_pct_angles.png",
             "interval_normalized/rat_comparison_speed_px_frame.png", "interval_normalized/interval_pct_speed_px_s.png",
             "interval_normalized/interval_pct_speed_px_frame.png"]


def _figures(run):
    figs = [run / f for f in FIG_ORDER if (run / f).exists()]
    figs += sorted((run / "stepwise").glob("rat_*.png"))
    for name in ("joint_angles", "positions", "trajectory", "speed_px_s", "confidence"):   # per-interval graphs
        figs += sorted(run.glob(f"interval_*/{name}.png"))
    figs += [f for f in sorted(run.glob("*.png")) if f not in figs]
    return figs


def _tables(run):
    names = ["statistical_results.csv", "rat_condition_means.csv", "stepwise/all_rats_change_table.csv", "stepwise/within_rat_summary.csv",
             "stepwise/ankle_mtp_within_rat.csv", "interval_summary.csv", "processed_intervals.csv", "issues.csv"]
    return [run / n for n in names if (run / n).exists()]
