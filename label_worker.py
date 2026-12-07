"""Auto-label one video with the v5 hindlimb tracker. Runs in the DEEPLABCUT environment.

  python label_worker.py video.mp4 keypoints.csv --model <DLC project> --tracker-dir <folder with track_fixed_window.py> --progress progress.json

Same two passes and QC as track_fixed_window.track (fixed corridor window -> steady hip anchor ->
training-geometry crop; joints out of leg reach or with likelihood < 0.4 are flagged), with
progress reporting. Writes the same keypoints table as the v5 videos.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out"); ap.add_argument("--model", required=True)
ap.add_argument("--tracker-dir", required=True); ap.add_argument("--progress", required=True)
ap.add_argument("--ffmpeg", default=""); ap.add_argument("--gpu", action="store_true")
ap.add_argument("--colour", default="auto", choices=["auto", "on", "off"],
                help="match this camera's colour/brightness to the training camera (auto: only for non-4K videos)")
ap.add_argument("--torch-dir", default="", help="folder with the CUDA build of PyTorch, loaded before the environment's own")
a = ap.parse_args()
if a.torch_dir:
    sys.path.insert(0, a.torch_dir)
sys.path.insert(0, a.tracker_dir)
prog = Path(a.progress)


def report(frac, msg):
    prog.write_text(json.dumps(dict(frac=frac, msg=msg, t=time.time())), encoding="utf-8")


report(0, "loading the model")
import subprocess, torch
import track_fixed_window as T
from fixedcrop import window, to_source, predict, best_snapshot
DEVICE = "cuda" if a.gpu and torch.cuda.is_available() else "cpu"

cap = cv2.VideoCapture(a.video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
w, h = int(cap.get(3)), int(cap.get(4)); cap.release()
# The model was trained on the 3840x2160 corridor camera. Other 16:9 sizes of the same view are
# scaled to 4K for the model; the keypoints are written back in this video's own pixels.
if abs(w / h - 16 / 9) > 0.02:
    sys.exit(f"ERROR: the hindlimb model needs the 16:9 corridor side view; this video is {w}x{h}")
S = w / 3840.0
if S != 1:
    print(f"video is {w}x{h}: frames are scaled x{1 / S:.3f} to 4K for the model, keypoints written in {w}x{h} px", flush=True)
from deeplabcut.pose_estimation_pytorch.apis import get_pose_inference_runner
train, snap = best_snapshot(a.model)
if DEVICE == "cpu":
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 4))
BATCH = 32 if DEVICE == "cuda" else 16
run = get_pose_inference_runner(model_config=train / "pytorch_config.yaml", snapshot_path=snap,
                                batch_size=BATCH, device=DEVICE, max_individuals=1)
where = f"GPU ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else "CPU"
print("model:", snap, "device:", where, flush=True)
if a.gpu and DEVICE == "cpu":
    print("NOTE: GPU requested but this environment's PyTorch has no CUDA support - running on the CPU", flush=True)


def frames():
    """Frames decoded by ffmpeg on the GPU (CUDA) when possible, else OpenCV."""
    if a.ffmpeg:
        cmd = [a.ffmpeg, "-loglevel", "error", *(["-hwaccel", "cuda"] if a.gpu else []), "-i", a.video,
               "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        k = w * h * 3
        while True:
            buf = p.stdout.read(k)
            if len(buf) < k:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        p.stdout.close(); p.wait()
        return
    c = cv2.VideoCapture(a.video)
    while True:
        ok, img = c.read()
        if not ok:
            break
        yield img
    c.release()


# Frame decoding and preparation (colour match, scaling, cropping) run in background threads while the GPU
# works on the previous batch, so the GPU is not left waiting for the CPU. Order and results are unchanged.
import queue, threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(6)


def prepared(items, fn, ahead=96):
    out, END = queue.Queue(ahead), object()

    def produce():
        dq = deque()
        try:
            for it in items:
                dq.append(POOL.submit(fn, it))
                while len(dq) > 24:
                    out.put(dq.popleft().result())
            while dq:
                out.put(dq.popleft().result())
            out.put(END)
        except BaseException as e:            # hand the error to the main thread
            out.put(e)
    threading.Thread(target=produce, daemon=True).start()
    while True:
        x = out.get()
        if x is END:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


def batched(imgs, lo, hi, label, batch=BATCH):
    out, buf, done, t0 = [], [], 0, time.time()
    for im in imgs:
        buf.append(im)
        if len(buf) == batch:
            out.append(predict(run, buf)); done += len(buf); buf = []
            eta = (time.time() - t0) / done * (n - done)
            report(lo + (hi - lo) * done / max(n, 1), f"{label} on the {where}: frame {done}/{n}, about {eta / 60:.1f} min left in this pass")
    if buf:
        out.append(predict(run, buf))
    return np.concatenate(out)


# Colour match: the corridor model was trained on the warm-lit 4K camera. A camera with other
# lighting (e.g. blue LEDs, blown highlights) is mapped onto the training camera's colour and
# brightness with ONE fixed per-video transform (Lab mean/std over frames sampled across the
# whole video), so every frame is treated identically. Only the model's input changes; the
# video, the review frames and the keypoint coordinates are not affected.
TRAIN_LAB_MEAN = np.array([102.98, 133.74, 127.54]); TRAIN_LAB_STD = np.array([49.62, 6.53, 9.74])
COLOUR = a.colour == "on" or (a.colour == "auto" and S != 1)
if COLOUR:
    report(0, "measuring this camera's colour")
    c = cv2.VideoCapture(a.video); smp = []
    for k in np.linspace(0, max(n - 1, 0), 24).astype(int):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, im = c.read()
        if ok:
            smp.append(cv2.cvtColor(cv2.resize(im, (384, 216)), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32))
    c.release()
    smp = np.concatenate(smp); VM, VS = smp.mean(0), smp.std(0) + 1e-6
    GAIN = (TRAIN_LAB_STD / VS).astype(np.float32); OFF = (TRAIN_LAB_MEAN - VM * GAIN).astype(np.float32)
    print(f"colour match on: video Lab mean {VM.round(1)} std {VS.round(1)} -> training camera", flush=True)


def colour(im):
    if not COLOUR:
        return im
    l = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32) * GAIN + OFF
    return cv2.cvtColor(np.clip(l, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def to4k(im):
    im = colour(im)
    return im if S == 1 else cv2.resize(im, (3840, 2160), interpolation=cv2.INTER_CUBIC)


p1 = to_source(batched(prepared(frames(), lambda im: window(to4k(im))), 0, .5, "pass 1 (find the rat)"))
anchor = T.anchor_from_pass1(p1)
xy = np.clip(np.round(anchor - [512, 410]), [0, 0], [3840 - 1024, 2160 - 1024]).astype(int)
# pass 2: the same 1024x1024 (4K px) training-geometry crop, cut from this video's own pixels
nxy = np.round(xy * S).astype(int); side = int(round(1024 * S))
crops = prepared(zip(frames(), nxy), lambda a: cv2.cvtColor(cv2.resize(colour(a[0][a[1][1]:a[1][1] + side, a[1][0]:a[1][0] + side]), (256, 256),
                                 interpolation=cv2.INTER_AREA if side >= 256 else cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
p2 = batched(crops, .5, 1, "pass 2 (place the joints)")
p2[:, :, :2] = (p2[:, :, :2] * (side / 256) + nxy[:, None, :]) / S     # -> 4K px for the QC
far = np.linalg.norm(p2[:, :, :2] - anchor[:, None, :], axis=2) > T.REACH
qc = np.where(p2[:, :, 2] < T.PCUT, "low_likelihood", np.where(far, "out_of_reach", "ok"))
p2[:, :, :2] *= S; anchor = anchor * S                                   # -> this video's px
kp = T.keypoint_table(p2, qc, anchor, fps or 30)
tmp = Path(a.out).with_suffix(".partial.csv"); kp.to_csv(tmp, index=False); tmp.replace(a.out)
report(1, "done")
print("labelled", len(kp), "frames")
