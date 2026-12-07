"""Step through a video frame by frame (to read the printed frame numbers).

  py frame_viewer.py path\\to\\video.mp4 [--start 0]

Keys: d / Right = next   a / Left = previous   D / A = +-10   g = go to frame   q / Esc = quit
The title bar shows the DECODED frame index (0 = first frame in the file). The number
printed on a labelled video is the displayed frame; compare the two to see the mapping.
"""
import argparse, sys
import cv2
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

RIGHT, LEFT = {ord("d"), 2555904, 65363}, {ord("a"), 2424832, 65361}


def fit(img, w=1600):
    return cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1]))) if img.shape[1] > w else img


def main():
    from gait_common import require_gui; require_gui()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.video); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); i = max(0, min(a.start, n - 1))
    win = "frame viewer"
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i); ok, img = cap.read()
        if not ok:
            break
        img = fit(img); cv2.putText(img, f"decoded index {i} / {n - 1}", (10, img.shape[0] - 12), 0, .8, (0, 255, 255), 2)
        cv2.imshow(win, img); cv2.setWindowTitle(win, f"{a.video}  decoded {i}/{n - 1}")
        k = cv2.waitKeyEx(0)
        if k in (ord("q"), 27):
            break
        if k in RIGHT: i = min(n - 1, i + 1)
        elif k in LEFT: i = max(0, i - 1)
        elif k == ord("D"): i = min(n - 1, i + 10)
        elif k == ord("A"): i = max(0, i - 10)
        elif k == ord("g"):
            try: i = max(0, min(n - 1, int(input("go to decoded frame: "))))
            except ValueError: pass
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
