"""Bionics Lab Cut - local dashboard. Start with run_bionics_lab_cut.cmd (or: python app.py), then open
http://127.0.0.1:8765 . The server listens on this computer only; nothing is uploaded anywhere."""
import json, mimetypes, shutil, sys, threading, time, traceback, webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import core, jobs

STATIC = core.APP / "static"


def J(o):
    def conv(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return None if not np.isfinite(x) else float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, Path):
            return str(x)
        raise TypeError(type(x))
    return json.dumps(o, default=conv, allow_nan=False).encode()


def clean_nan(v):
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    # ---------------------------------------------------------- helpers
    def send(self, code, body=b"", ctype="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def ok(self, o):
        self.send(200, J(o))

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def q(self):
        return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

    def rec(self, a):
        return core.rec_dir(a["exp"], a["sub"], a["cond"], a["rec"])

    def file(self, p):
        p = Path(p)
        if not p.is_file():
            return self.send(404, b"not found", "text/plain")
        size = p.stat().st_size; ctype = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        if rng and rng.startswith("bytes="):
            s, _, e = rng[6:].partition("-")
            a = int(s) if s else max(0, size - int(e)); b = int(e) if s and e else size - 1
            b = min(b, size - 1)
            self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype); self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1)); self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(p, "rb") as f:
            f.seek(a); left = b - a + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk); left -= len(chunk)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

    # ---------------------------------------------------------- routing
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PUT(self):
        self.route("PUT")

    def route(self, method):
        path = urlparse(self.path).path
        try:
            if method == "GET" and (path == "/" or path.startswith("/static/")):
                f = STATIC / ("index.html" if path == "/" else unquote(path[8:]))
                return self.file(core.inside(STATIC, f))
            if method == "GET" and path.startswith("/files/"):
                return self.file(core.inside(core.root(), core.root() / unquote(path[7:])))
            fn = getattr(self, f"{method.lower()}_{path.strip('/').replace('/', '_').replace('api_', '', 1)}", None)
            if fn is None:
                return self.send(404, J({"error": f"no route {method} {path}"}))
            fn()
        except (ValueError, KeyError, FileNotFoundError) as e:
            self.send(400, J({"error": str(e)}))
        except Exception as e:
            traceback.print_exc()
            self.send(500, J({"error": f"{type(e).__name__}: {e}"}))

    # ---------------------------------------------------------- API
    def get_state(self):
        s = core.settings()
        exps = []
        for e in core.experiments():
            subs = []
            for sname in core.subjects(e):
                recs = core.recordings(e, sname)
                subs.append(dict(name=sname, counts={c: len(v) for c, v in recs.items()},
                                 stages=[r.get("stage") for v in recs.values() for r in v]))
            exps.append(dict(name=e, subjects=subs))
        self.ok(dict(experiments=exps, jobs=jobs.public(), data_root=str(core.root()), first_frame_number=s["first_frame_number"], gpu=core.gpu_info()))

    def get_jobs(self):
        self.ok(jobs.public())

    def post_experiment(self):
        self.ok({"name": core.create_experiment(self.body()["name"])})

    def _busy_under(self, d):
        """Before deleting: stop (not wait for) every job on it - queued jobs are dropped, running ones stop."""
        jobs.stop_under(jobs.rel(d))

    def post_delete_subject(self):
        b = self.body(); d = core.subj_dir(b["exp"], b["sub"])
        if b.get("confirm") != d.name:
            raise ValueError("type the subject's name to confirm")
        self._busy_under(d)
        self.ok({"moved_to": str(core.move_to_deleted(d))})

    def post_delete_experiment(self):
        b = self.body(); d = core.exp_dir(b["exp"])
        if b.get("confirm") != d.name:
            raise ValueError("type the experiment's name to confirm")
        self._busy_under(d)
        self.ok({"moved_to": str(core.move_to_deleted(d))})

    def post_subject(self):
        b = self.body()
        self.ok(core.create_subject(b["exp"], b["name"]))

    def get_subject(self):
        a = self.q(); d = core.subj_dir(a["exp"], a["sub"])
        prof = json.loads((d / "profile.json").read_text(encoding="utf-8"))
        self.ok(dict(profile=prof, recordings=core.recordings(a["exp"], a["sub"]),
                     ranges=core.read_ranges(a["exp"], a["sub"]).to_dict("records"),
                     runs=core.list_runs(d / "analysis"), rel=d.relative_to(core.root()).as_posix()))

    def put_upload(self):
        """Raw file body, streamed to <recording>/raw/<name>."""
        a = self.q(); d = self.rec(a)
        if jobs.active(jobs.rel(d)) if d.exists() else False:
            raise ValueError("this recording is being processed; wait for it to finish")
        raw = d / "raw"; raw.mkdir(parents=True, exist_ok=True)
        kind = a["kind"]; name = core.safe_name(a["name"])
        is_video = Path(name).suffix.lower() in core.VIDEO_EXT
        if (kind == "video") != is_video:
            raise ValueError(f"{name}: expected a {'video (.mjpeg/.mjpg/.avi/.mp4)' if kind == 'video' else 'timestamps'} file")
        for old in raw.iterdir():                        # one video + one timestamps file per recording
            if (old.suffix.lower() in core.VIDEO_EXT) == is_video:
                old.unlink()
        n = int(self.headers.get("Content-Length") or 0); tmp = raw / (name + ".uploading")
        with open(tmp, "wb") as f:
            left = n
            while left > 0:
                chunk = self.rfile.read(min(8 << 20, left))
                if not chunk:
                    raise ValueError("upload interrupted")
                f.write(chunk); left -= len(chunk)
        tmp.replace(raw / name)
        if core.status(d).get("stage") in (None, "new"):
            core.set_status(d, stage="uploaded")
        self.ok({"saved": name, "bytes": n})

    def post_timestamps_check(self):
        b = self.body(); d = self.rec(b); _, tsf = core.find_raw(d)
        if tsf is None:
            return self.ok({"info": None})
        try:
            self.ok({"info": core.parse_timestamps(tsf)[2]})
        except ValueError as e:
            self.ok({"error": str(e)})

    def post_process(self):
        b = self.body(); d = self.rec(b)
        if jobs.active(jobs.rel(d)):
            raise ValueError("already being processed")
        vid, ts = core.find_raw(d)
        if vid is None:
            raise ValueError("upload the video first")
        if ts is not None:
            core.parse_timestamps(ts)                  # fail early with a clear message
        if b.get("fps"):
            core.set_status(d, fps_override=float(b["fps"]))
        core.set_status(d, stage="queued", error=None)
        self.ok(jobs.start_pipeline(d)["id"])

    def post_action(self):
        b = self.body(); d = self.rec(b); act = b["action"]
        # Jobs on one recording run side by side; only the conversion must finish first (the others read video.mp4).
        if act == "convert" and jobs.active(jobs.rel(d)):
            raise ValueError("this recording is being processed; wait for it to finish")
        if act in ("label", "render", "numbered") and jobs.active(jobs.rel(d), {"convert"}):
            raise ValueError("this recording is still being converted; the next steps start by themselves")
        if act == "convert":
            jobs.start_pipeline(d)
        elif act == "label":
            jobs.submit_label(d)
        elif act == "render":
            jobs.submit_render(d)
        elif act == "numbered":
            jobs.submit_numbered(d)
        elif act == "approve":
            core.set_status(d, stage="reviewed", reviewed_at=datetime.now().isoformat(timespec="seconds"))
            if core.status(d).get("labeled_stale"):
                jobs.submit_render(d)
        elif act == "unapprove":
            core.set_status(d, stage="labelled")
        elif act == "delete":
            self._busy_under(d)
            core.READER.forget(d / "video.mp4"); shutil.rmtree(d)
        else:
            raise ValueError("unknown action")
        self.ok({"ok": True})

    def get_review(self):
        a = self.q(); d = self.rec(a)
        if not (d / "keypoints.csv").exists():
            raise ValueError("this recording has not been auto-labelled yet")
        xy, src, kp = core.points(d); fr = core.frames_table(d)
        st = core.status(d)
        self.ok(dict(n=len(xy), base=core._base(), names=core.NAMES,
                     colors=["#%02x%02x%02x" % (c[2], c[1], c[0]) for c in core.COLORS],
                     xy=np.where(np.isfinite(xy), np.round(xy, 1), None).tolist(), src=src.tolist(),
                     time=[clean_nan(float(x)) for x in fr.time_s[:len(xy)]], flags=core.flags(xy, src, kp, core.px_scale(d)),
                     corrections=core.read_corrections(d).replace({np.nan: None}).to_dict("records"),
                     width=st.get("width", 3840), height=st.get("height", 2160), view=core.view_for(d), status=st,
                     anchor=np.round(kp[["anchor_x", "anchor_y"]].to_numpy(float), 1).tolist()))

    def get_frame(self):
        a = self.q(); d = self.rec(a)
        region = [float(a[k]) for k in ("x0", "y0", "x1", "y1")]
        jpg, reg = core.frame_jpeg(d, int(a["i"]), region, int(float(a.get("w", 1400))))
        self.send(200, jpg, "image/jpeg", {"X-Region": ",".join(map(str, reg))})

    def get_candidates(self):
        a = self.q(); self.ok(core.candidates(self.rec(a), int(a["i"]), a["joint"]))

    def post_correct(self):
        b = self.body(); d = self.rec(b)
        core.correct(d, int(b["frame"]), b["joint"], b["action"], b.get("x"), b.get("y"), b.get("option", ""))
        self.ok({"ok": True})

    def post_ranges(self):
        b = self.body(); df = core.save_ranges(b["exp"], b["sub"], b["rows"]); self.ok({"saved": len(df)})

    def post_analyze(self):
        b = self.body(); d = core.subj_dir(b["exp"], b["sub"])
        only = (b["cond"], b["rec"]) if b.get("rec") else None      # one video, or all of this subject's videos
        if only:
            core.rec_dir(b["exp"], b["sub"], *only)                   # validates the names
        folder = d / "analysis" / datetime.now().strftime("%Y%m%d_%H%M%S")
        k = 2
        while folder.exists():                                          # two clicks in the same second
            folder = folder.with_name(folder.name[:15] + f"_{k}"); k += 1
        title = f"Analyse {b['sub']} " + (f"{only[0]}/{only[1]}" if only else "(all videos)")
        j = jobs.submit("analysis", "analysis", folder.relative_to(core.root()).as_posix(),
                        lambda p: core.run_analysis([(b["exp"], b["sub"])], folder, p, only), title=title)
        self.ok(j["id"])

    def get_overview(self):
        a = self.q(); d = core.exp_dir(a["exp"])
        subs = []
        for s in core.subjects(a["exp"]):
            rg = core.read_ranges(a["exp"], s)
            inc = rg[rg.include.astype(str).str.lower().isin(["1", "true", "yes"])] if len(rg) else rg
            subs.append(dict(name=s, baseline=int((inc.condition == "Baseline").sum()) if len(inc) else 0,
                             stim=int((inc.condition == "Stim").sum()) if len(inc) else 0))
        self.ok(dict(subjects=subs, runs=core.list_runs(d / "_overview")))

    def post_overview(self):
        b = self.body(); d = core.exp_dir(b["exp"])
        pairs = [(b["exp"], s) for s in (b.get("subjects") or core.subjects(b["exp"]))]
        folder = d / "_overview" / datetime.now().strftime("%Y%m%d_%H%M%S")
        j = jobs.submit("analysis", "overview", folder.relative_to(core.root()).as_posix(),
                        lambda p: core.run_analysis(pairs, folder, p), title=f"All subjects - {b['exp']}")
        self.ok(j["id"])

    def get_table(self):
        a = self.q(); p = core.inside(core.root(), core.root() / a["path"])
        df = pd.read_csv(p)
        if len(df) > 400:
            df = df.head(400)
        self.ok(dict(columns=list(df.columns), rows=df.round(4).astype(object).where(df.notna(), None).values.tolist()))


def main():
    s = core.settings(); jobs.recover_on_start()
    srv = ThreadingHTTPServer(("127.0.0.1", int(s["port"])), H)
    url = f"http://127.0.0.1:{s['port']}"
    print(f"Bionics Lab Cut running at {url}\nData folder: {core.root()}\nClose this window to stop the app.")
    if "--no-browser" not in sys.argv:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    srv.serve_forever()


if __name__ == "__main__":
    main()
