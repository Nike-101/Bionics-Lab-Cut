"""Runs one video-drawing job in its own process, so the dashboard stays responsive while videos are made.

  python job_worker.py numbered|render <recording folder> <progress.json>

Progress is written to progress.json as {"frac", "msg"}; at the end it also holds "status": the
status.json changes, which the server applies (only the server writes status.json, so parallel
jobs on the same recording never overwrite each other's changes).
"""
import json, sys, time
from pathlib import Path

kind, d, pf = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
import core

changes = {}


def capture(_d, **kw):                    # collect status changes instead of writing status.json here
    changes.update(kw); s = core.status(_d); s.update(changes); return s


core.set_status = capture


def report(frac, msg=""):
    tmp = pf.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(frac=frac, msg=msg, t=time.time(), status=changes)), encoding="utf-8"); tmp.replace(pf)


fn = {"numbered": core.render_numbered, "render": core.render_labeled}[kind]
fn(d, report)
report(1, "finished")
