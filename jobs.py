"""Background job queues. The queues run side by side, and each has several workers:
  video     conversion, frame-numbered video, labelled-video drawing   (settings "video_workers", default 3)
  label     DeepLabCut auto-labelling on the GPU                       (settings "label_workers", default 2)
  analysis  gait analysis runs                                         (1)
Heavy work runs in separate processes at below-normal priority, so the review page stays quick while
videos are being made. Two jobs of the same kind never run on the same recording at once, and pressing
a button twice does not queue the same job twice.
"""
import itertools, json, queue, subprocess, sys, threading, time, traceback
from pathlib import Path
import core

_ids = itertools.count(1)
JOBS = {}
_lock = threading.Lock()


_running = set()          # (kind, target) of running jobs


class Cancelled(Exception):
    """Raised from a job's progress callback once the job has been asked to stop."""


class Q:
    def __init__(self, name, workers=1):
        self.name, self.q = name, queue.Queue()
        for _ in range(max(1, int(workers))):
            threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            job, fn = self.q.get()
            if job["status"] == "cancelled":
                continue
            key = (job["kind"], job["target"])
            with _lock:
                busy = key in _running
                if not busy:
                    _running.add(key); job.update(status="running", started=time.time())
            if busy:                                   # same job already running on this recording: wait for it
                self.q.put((job, fn)); time.sleep(0.5); continue
            try:
                self.run(job, fn)
            finally:
                with _lock:
                    _running.discard(key)

    def run(self, job, fn):
        def progress(f, m=""):
            if job.get("cancel"):                      # stop_under() asked this job to stop
                raise Cancelled()
            job.update(progress=round(float(f), 4), message=m)
        try:
            res = fn(progress)
            if job.get("cancel"):
                raise Cancelled()
            job.update(status="done", progress=1, message="finished", result=res if isinstance(res, (dict, list, str)) else None)
            for nxt in job.get("then", []):
                nxt()
        except Cancelled:
            job.update(status="cancelled", message="stopped")
        except Exception as e:
            job.update(status="error", message=str(e), trace=traceback.format_exc()[-3000:])
            if job.get("on_error"):
                job["on_error"](str(e))
        job["ended"] = time.time()


_S = core.settings()
QUEUES = {"video": Q("video", _S.get("video_workers", 3)), "label": Q("label", _S.get("label_workers", 2)),
          "analysis": Q("analysis", 1)}
BELOW_NORMAL = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def submit(qname, kind, target, fn, then=(), on_error=None, title=""):
    with _lock:                                        # already waiting in the queue: don't add it twice
        for j in JOBS.values():
            if j["kind"] == kind and j["target"] == target and j["status"] == "queued":
                return j
    job = dict(id=next(_ids), queue=qname, kind=kind, target=target, title=title or f"{kind}: {target}", status="queued",
               progress=0, message="waiting", created=time.time(), then=list(then), on_error=on_error)
    with _lock:
        JOBS[job["id"]] = job
    QUEUES[qname].q.put((job, fn))
    return job


def public():
    keep = ("id", "queue", "kind", "target", "title", "status", "progress", "message", "created", "started", "ended")
    now = time.time()
    out = [{k: j.get(k) for k in keep} for j in JOBS.values() if j["status"] in ("queued", "running") or now - (j.get("ended") or now) < 900]
    return sorted(out, key=lambda j: -j["id"])


def active(target, kinds=None):
    return [j for j in JOBS.values() if j["target"] == target and j["status"] in ("queued", "running")
            and (kinds is None or j["kind"] in kinds)]


def stop_under(prefix, timeout=60):
    """Stop every job on a recording / subject / experiment (prefix = its path relative to the data root),
    so it can be deleted without waiting: queued jobs are dropped, running ones stop their worker process."""
    p = prefix.rstrip("/") + "/"
    mine = lambda j: (j["target"] + "/").startswith(p)
    with _lock:
        for j in JOBS.values():
            if mine(j) and j["status"] == "queued":
                j.update(status="cancelled", message="stopped", ended=time.time())
            elif mine(j) and j["status"] == "running":
                j["cancel"] = True
    t0 = time.time()
    while any(mine(j) and j["status"] == "running" for j in list(JOBS.values())):
        if time.time() - t0 > timeout:
            raise ValueError("a job on it did not stop in time - try again in a moment")
        time.sleep(0.3)


# ------------------------------------------------------------------ pipeline steps
def rel(d):
    return Path(d).relative_to(core.root()).as_posix()


def start_pipeline(d, label=True):
    """convert -> (numbered video  ||  auto-label -> labelled video)."""
    t = rel(d)
    nm = Path(d).name

    def after_convert():
        submit_numbered(d)
        if label:
            submit_label(d)

    return submit("video", "convert", t, lambda p: core.convert(d, p), then=[after_convert],
                  on_error=lambda e: core.set_status(d, stage="error", error=f"conversion: {e}"), title=f"Convert {t}")


def in_process(kind, d, progress):
    """Run core.render_numbered / render_labeled in a separate python process (job_worker.py)."""
    d = Path(d); pf = d / f"{kind}_progress.json"; pf.unlink(missing_ok=True)
    p = subprocess.Popen([sys.executable, str(core.APP / "job_worker.py"), kind, str(d), str(pf)], cwd=core.APP,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=core._NOWIN | BELOW_NORMAL)
    err = []
    threading.Thread(target=lambda: err.extend(p.stderr.read().decode(errors="replace").splitlines()), daemon=True).start()
    st = {}
    try:
        while True:
            done = p.poll() is not None
            try:
                st = json.loads(pf.read_text(encoding="utf-8"))
            except (ValueError, KeyError, OSError):
                pass
            progress(min(st.get("frac", 0), .999), st.get("msg", "starting"))   # raises Cancelled when stopped
            if done:
                break
            time.sleep(1)
    except BaseException:
        p.kill(); p.wait()
        raise
    time.sleep(0.2)
    if p.returncode:
        raise RuntimeError(" | ".join([l for l in err if l.strip()][-3:]) or f"worker exited with code {p.returncode}")
    pf.unlink(missing_ok=True)
    return core.set_status(d, **(st.get("status") or {}))


def submit_numbered(d):
    t = rel(d)
    return submit("video", "numbered", t, lambda p: in_process("numbered", d, p), title=f"Frame numbers {t}")


def submit_render(d):
    t = rel(d)
    core.READER.forget(Path(d) / "labeled.mp4")
    return submit("video", "render", t, lambda p: in_process("render", d, p), title=f"Draw markers {t}",
                  on_error=lambda e: core.set_status(d, error=f"drawing: {e}"))


BLOCKED = 4551          # Windows: "An Application Control policy has blocked this file" (Smart App Control)
BLOCK_WAITS = (5, 15, 30, 60, 120, 240)


def launch_retrying(cmd, lf, d, progress):
    """Start the DeepLabCut worker. Smart App Control sometimes refuses the (unsigned) conda python for a
    moment and lets the very same file run seconds later, so a refusal is retried after a short wait
    instead of failing the recording. A permanent block still fails after the last try (~8 minutes)."""
    for i, wait in enumerate((0,) + BLOCK_WAITS):
        if wait:
            progress(0, f"Windows Smart App Control refused to start DeepLabCut; trying again in {wait} s "
                        f"(attempt {i + 1} of {len(BLOCK_WAITS) + 1})")
            time.sleep(wait)
        try:
            return subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    creationflags=core._NOWIN | BELOW_NORMAL)
        except OSError as e:
            if getattr(e, "winerror", None) != BLOCKED or i == len(BLOCK_WAITS):
                if getattr(e, "winerror", None) == BLOCKED:
                    raise RuntimeError(f"{e} - Windows Smart App Control kept blocking the DeepLabCut python "
                                       f"after {len(BLOCK_WAITS) + 1} tries; see SMART_APP_CONTROL.md") from e
                raise
            core.log(d, f"label: launch blocked by Smart App Control (try {i + 1}), retrying")


def submit_label(d):
    t = rel(d)
    core.set_status(d, stage="queued for labelling", error=None)

    def run(progress):
        s = core.settings(); d_ = Path(d)
        core.set_status(d_, stage="labelling", error=None)
        pf = d_ / "label_progress.json"
        cmd = [s["dlc_python"], str(core.APP / "label_worker.py"), str(d_ / "video.mp4"), str(d_ / "keypoints.csv"),
               "--model", s["model"], "--tracker-dir", s["tracker_dir"], "--progress", str(pf), "--ffmpeg", core.ffmpeg()]
        if core.gpu_info():
            cmd.append("--gpu")
            if core.cuda_torch_dir():
                cmd += ["--torch-dir", core.cuda_torch_dir()]
        core.log(d_, "label: " + " ".join(cmd))
        with open(d_ / "label_log.txt", "w", encoding="utf-8") as lf:
            p = launch_retrying(cmd, lf, d_, progress)
            st = {"frac": 0, "msg": "starting DeepLabCut"}
            try:
                while p.poll() is None:
                    time.sleep(1)
                    try:
                        st = json.loads(pf.read_text(encoding="utf-8"))
                    except (ValueError, KeyError, OSError):
                        pass
                    progress(st.get("frac", 0), st.get("msg", ""))     # raises Cancelled when stopped
            except BaseException:
                p.kill(); p.wait()
                raise
        if p.returncode:
            tail = (d_ / "label_log.txt").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
            raise RuntimeError("auto-labelling failed: " + " | ".join(tail))
        core.set_status(d_, stage="drawing markers")
        return {"keypoints": "ok"}

    return submit("label", "label", t, run, then=[lambda: submit_render(d)],
                  on_error=lambda e: core.set_status(d, stage="error", error=e), title=f"Auto-label {t}")


def recover_on_start():
    """Resume recordings whose processing was cut off when the app was closed: the missing step is
    queued again automatically (conversion, auto-labelling or drawing the labelled video)."""
    for exp in core.experiments():
        for sub in core.subjects(exp):
            for c in core.CONDS:
                cd = core.subj_dir(exp, sub) / c
                for d in (cd.iterdir() if cd.exists() else []):
                    st = core.status(d).get("stage")
                    if st not in ("converting", "labelling", "queued for labelling", "drawing markers", "interrupted"):
                        continue
                    try:
                        if not (d / "video.mp4").exists():          # conversion writes video.mp4 only when complete
                            start_pipeline(d)
                        else:
                            if not (d / "numbered.mp4").exists():
                                submit_numbered(d)
                            if st in ("labelling", "queued for labelling") or not (d / "keypoints.csv").exists():
                                submit_label(d)
                            else:
                                submit_render(d)
                        core.log(d, f"resumed automatically after the app was closed while {st}")
                    except Exception as e:                           # leave it for the Retry button
                        core.set_status(d, stage="interrupted", error=f"the app was closed while {st}; press Retry ({e})")
