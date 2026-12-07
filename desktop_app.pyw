"""Bionics Lab Cut as a desktop app: opens the dashboard in its own window (no browser tabs, no
black console window).

- Starts the local server in the background if it is not already running.
- Opens a Microsoft Edge (or Chrome) "app" window on it, using its own profile in
  %LOCALAPPDATA%\\BionicsLabCut\\window so it behaves as a separate program with the rat icon.
- When the window is closed, the server keeps going until every background job (conversion,
  labelling, drawing, analysis) has finished, then stops by itself. Nothing is cut off.

Everything stays on this computer (127.0.0.1); nothing goes to the internet.
Run with pythonw.exe (the Desktop / Start menu shortcuts do this).
"""
import ctypes, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent
SETTINGS = json.loads((APP / "settings.json").read_text(encoding="utf-8"))
URL = f"http://127.0.0.1:{int(SETTINGS.get('port', 8765))}"
HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "BionicsLabCut"
HOME.mkdir(parents=True, exist_ok=True)
NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def message(text):
    ctypes.windll.user32.MessageBoxW(None, text, "Bionics Lab Cut", 0x10)


def get(path, timeout=2):
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def server_up():
    try:
        get("/api/jobs", 1); return True
    except Exception:
        return False


def busy():
    try:
        return any(j.get("status") in ("queued", "running") for j in get("/api/jobs", 5))
    except Exception:
        return False


def browser():
    cands = [Path(os.environ.get(v, "")) / p for v in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")
             for p in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")]
    return next((str(c) for c in cands if c.is_file()), None)


def main():
    server = None
    if not server_up():
        py = Path(sys.executable)
        py = py.with_name("python.exe") if py.name.lower() == "pythonw.exe" else py   # console-less via CREATE_NO_WINDOW
        log = open(HOME / "server_log.txt", "a", encoding="utf-8")
        log.write(f"\n===== started {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"); log.flush()
        server = subprocess.Popen([str(py), str(APP / "app.py"), "--no-browser"], cwd=APP, stdout=log, stderr=subprocess.STDOUT,
                                  creationflags=NOWIN)
        for _ in range(120):
            if server_up():
                break
            if server.poll() is not None:
                message(f"Bionics Lab Cut could not start.\nDetails: {HOME / 'server_log.txt'}"); return
            time.sleep(0.25)
        else:
            message(f"Bionics Lab Cut did not start in time.\nDetails: {HOME / 'server_log.txt'}"); return

    exe = browser()
    if not exe:
        import webbrowser
        webbrowser.open(URL)
        message("Microsoft Edge / Chrome was not found, so the app opened in your default browser.\n"
                "Press OK to stop Bionics Lab Cut when you are done.")
    else:
        win = subprocess.Popen([exe, f"--app={URL}", f"--user-data-dir={HOME / 'window'}", "--window-size=1500,950",
                                "--no-first-run", "--no-default-browser-check", "--disable-features=Translate"])
        win.wait()                                           # until the app window is closed

    if server is not None:     # finish background work, and stay up while any app window is (re)opened
        quiet = 0
        while quiet < 2:
            time.sleep(10)
            quiet = quiet + 1 if not busy() and not window_open() else 0
        server.terminate()


def window_open():
    """True if a Bionics Lab Cut app window is open (its title is exactly the app name)."""
    u = ctypes.windll.user32; found = []
    proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def cb(h, _):
        if u.IsWindowVisible(h):
            buf = ctypes.create_unicode_buffer(256); u.GetWindowTextW(h, buf, 256)
            if buf.value == "Bionics Lab Cut":
                found.append(h)
        return True
    u.EnumWindows(proc(cb), 0)
    return bool(found)


if __name__ == "__main__":
    main()
