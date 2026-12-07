"""Fixed-window pose inference: no per-frame tracking, no zoom jitter.

The camera never moves and the rat always walks along the same corridor, so a
single fixed window (CROP, full-res px) always contains the whole hindlimb.
It is shrunk 4x -- the exact scale the model was trained at -- and the
fully-convolutional network is run on the whole window.
"""
from pathlib import Path
import os
import numpy as np, cv2

BASE = Path(__file__).resolve().parent.parent          # the Bionics Lab Cut folder
MODEL = BASE / 'model' / 'hindlimb-refit4'                # default model (the app passes its own --model)
os.environ.setdefault('NUMBA_CACHE_DIR', str(BASE / 'work' / 'numba-cache'))
os.environ.setdefault('MPLCONFIGDIR', str(BASE / 'work' / 'matplotlib'))
os.environ.setdefault('DLClight', 'True')

SCALE = 4                         # training scale: 1024 px source -> 256 px
CROP = (640, 840, 3840, 1864)     # x0, y0, x1, y1 in 3840x2160 source pixels
NAMES = ['Hip', 'Knee', 'Ankle', 'MTP', 'Toe']


def window(img, crop=CROP):
    x0, y0, x1, y1 = crop
    sub = img[y0:y1, x0:x1]
    sub = cv2.resize(sub, ((x1 - x0) // SCALE, (y1 - y0) // SCALE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)


def to_source(pose, crop=CROP):
    """(N,5,3) window predictions -> source pixel coordinates."""
    pose = np.array(pose, float)
    pose[..., 0] = pose[..., 0] * SCALE + crop[0]
    pose[..., 1] = pose[..., 1] * SCALE + crop[1]
    return pose


def best_snapshot(model=MODEL):
    """(train folder, best snapshot) of a DLC project; highest-epoch 'snapshot-best-*'."""
    train = next(Path(model).glob('dlc-models-pytorch/*/*/train'))
    best = max(train.glob('snapshot-best-*.pt'), key=lambda f: int(f.stem.split('-')[-1]))
    return train, best


def runner(batch_size=8, model=None):
    import torch
    torch.set_num_threads(max(1, os.cpu_count() - 4))
    from deeplabcut.pose_estimation_pytorch.apis import get_pose_inference_runner
    train, snap = best_snapshot(model or MODEL)
    print('model:', snap, flush=True)
    return get_pose_inference_runner(model_config=train / 'pytorch_config.yaml',
                                     snapshot_path=snap,
                                     batch_size=batch_size, device='cpu', max_individuals=1)


def predict(run, rgb_windows):
    out = run.inference(rgb_windows)
    return np.stack([o['bodyparts'][0] for o in out])     # (N,5,3) window px
