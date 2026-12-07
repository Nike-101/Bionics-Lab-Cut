# Bionics Lab Cut – local gait dashboard

Double-click **Bionics Lab Cut** (the rat icon) on the Desktop, or search for it in the Start menu.
- It opens as its own desktop window: no browser tabs and no black console window.
- It uses Microsoft Edge's app mode with a separate profile, so it doesn't mix with your normal browsing.
- To stop it, close the window. Any videos still being converted or labelled, or analyses still running, finish in the background first, then the app stops by itself.
- The launcher is `desktop_app.pyw`, and its server log is `%LOCALAPPDATA%\BionicsLabCut\server_log.txt`.
- You can still open the dashboard in any browser at http://127.0.0.1:8765 while the app is running.

Everything runs on this computer. The server only listens on 127.0.0.1, so other computers cannot reach it, and nothing is uploaded to the internet. "Upload" in the app means copying a file from your disk into the app's data folder.

## Setting it up on another computer

Bionics Lab Cut is a local app: it runs on a Windows PC with an NVIDIA GPU, not on a website. Everything it needs is in this repository:

| folder | what it is |
|---|---|
| (top level), `static/` | the app: server, job queues, labelling worker, web interface |
| `model/hindlimb-refit4/` | the trained DeepLabCut hind-limb model (ResNet-50, best snapshot `snapshot-best-144.pt`, 95 MB) used for auto-tracking Hip, Knee, Ankle, MTP and Toe |
| `tracker/` | the fixed-window tracker: `fixedcrop.py` (corridor window), `track_fixed_window.py` (two-pass tracking + QC), `posttrack.py` (cleanup rules) |
| `gait_toolkit/` | the gait analysis scripts (angles, speeds, 0–100 % intervals, figures, statistics); see its own README |

The app uses these folders by default. Only videos, labels and results stay out of the repository.

Steps:
1. Install Python 3.12, then `pip install -r requirements.txt` (ideally in a virtual environment).
2. Install a DeepLabCut 3 (PyTorch engine) conda environment for the auto-tracking, e.g. `conda create -n DEEPLABCUT python=3.11` then `pip install "deeplabcut>=3"`. For the GPU, install a CUDA build of PyTorch in that environment (from pytorch.org); or put one in a separate folder and set `cuda_torch_dir`.
3. Copy `settings.example.json` to `settings.json`, then set `data_root` (where your data goes) and `dlc_python` (the `python.exe` of the DeepLabCut environment).
4. Run `python app.py` and open http://127.0.0.1:8765, or use `desktop_app.pyw` for the desktop window.

> **Auto-labelling fails with `[WinError 4551] An Application Control policy has blocked this file`?** Windows Smart App Control is blocking the DeepLabCut environment's Python. See **[SMART_APP_CONTROL.md](SMART_APP_CONTROL.md)** for how to recognise it and how to get it running.

The model was trained on the 3840×2160 corridor side camera of the Harvard Bionics Lab rig (see **Limits**). Other setups will need their own model: train one with DeepLabCut on the same five joints and point `model` at it.

## GPU

All heavy processing runs on the NVIDIA GPU (RTX 5080). The header shows which GPU is in use.
- **Video conversion and drawing:** frames are decoded with CUDA and encoded with NVENC. If the GPU encoder isn't available, the app falls back to the CPU automatically.
- **Auto-labelling:** DeepLabCut runs on CUDA. The DEEPLABCUT environment itself is unchanged. Its labelling worker loads the CUDA build of PyTorch (2.14.1+cu130) from `wha\work\torch_cu130` in front of the environment's CPU build. A full copy of the environment can't be used, because Windows Application Control blocks the copied DLLs. GPU and CPU labels are identical (largest difference 0.02 px).
- **Analysis:** statistics and plots are lightweight and run on the CPU.
- **Parallel processing:** 2 recordings are auto-labelled at the same time on the GPU, and 3 video jobs (conversion, frame numbers, drawing markers) run side by side. While the GPU works on one batch, the next frames are prepared in background threads. All heavy work runs in separate processes at below-normal priority, so reviewing and marking stay quick while videos are being made, even in a second window. The labels are identical to labelling one recording at a time.

Set `"use_gpu": false` in `settings.json` to force CPU processing.

## Workflow

1. **Experiment and subject profile.** In the top bar, use **+ New experiment**. In the left panel, type the rat's name and press **Create**. The name is all a profile needs. Each profile gets a `Baseline` folder and a `Stim` folder.
2. **Videos (tab 1).**
   - Drop a whole camera folder (e.g. `gragas_stimulation`) into the Stim box, or `gragas_baseline` into the Baseline box. Use **choose a folder** to pick one instead.
     - Every `.mjpeg` in the folder is picked up with its `.timestamps.txt`.
     - If the folder has a `camera_recordings.csv`, it is used to pair each video with its timestamps file, and the camera's resolution, fps and frame count are shown.
     - Files that aren't used are listed.
     - Dropping a `*_stimulation` folder on Baseline, or a `*_baseline` folder on Stim, shows a warning.
     - If several folders are dropped at once (e.g. `taliyah_stimulation`, `_2` and `_3`), recordings are named `<folder>-trial_0001` so they don't overwrite each other.
   - You can still drop loose MJPEG and timestamps files.
   - Video and timestamps files are paired by name, e.g. `trial_3.mjpeg` with `trial_3_timestamps.csv`. Check the pairing table before pressing **Upload & process**.
   - Each recording then goes through these steps in the background:
     - **Convert:** the recording becomes `video.mp4` with exactly one MP4 frame per camera frame. The frame rate comes from the timestamps, and `frames.csv` stores each frame's time.
     - **Numbered video and auto-labelling run in parallel.**
       - `numbered.mp4` has the frame number and time printed on every frame.
       - The v5 hind-limb model (hindlimb-refit4, the same fixed-window tracker and QC as the reviewed videos) places Hip, Knee, Ankle, MTP and Toe.
     - **Labelled video:** `labeled.mp4` draws the markers with the same cleanup rules as before. Points are accepted or bridged across short gaps, never smoothed, and a point that can't be trusted is left blank, never guessed.
3. **Review labels (tab 2).**
   - Step through the frames. Frames worth a look are listed and also marked on the timeline: a joint missing, a joint only gap-filled, low confidence, or a sudden jump.
   - Click a joint to get numbered placement options on the image:
     - the model's own guess
     - the point in line with the neighbouring frames
     - the previous or next frame's position
     - the usual offset from the neighbouring joint
   - Then press **Use n** (or the key 1–9). Other choices: **No marker**, or **Place by clicking** as a last resort.
   - Corrections apply to that one frame only and are saved in `corrections.csv`. The original model output is never changed.
   - **✎ Mark missing joints** is a quick mode for placing joints the model missed:
     - First tick every joint you want to mark (or **Select all**), then press **Start marking →** (`Enter`). Each joint shows how many frames are missing it, and the list then shows only frames missing a ticked joint.
     - On each frame you are asked for the ticked joints that are missing there, in order Hip → Knee → Ankle → MTP → Toe. Click on the image where the joint is: the marker and skeleton appear at once, the click is saved, and it moves on to the next joint; after the last one it jumps to the next frame that needs marking. **Change joints** goes back to the ticking step.
     - **Delete** (button or `Del`) removes the selected joint's marker on the current frame.
     - **Drag** any existing marker to move it; the skeleton follows while you drag. Dragging also works outside this mode.
     - Keys: `1`–`5` tick a joint (while ticking) or switch to it (while marking), `N` next frame to mark, `Del` delete, `U` undo the last change (mark, move or delete), `Esc` stop.
     - **✓ Finish marking & save into video** (in the bar, and on the top button while marking) leaves marking mode and redraws `labeled.mp4` with your marks. Each mark is already saved the moment you make it; `Esc` leaves marking mode without redrawing.
   - **✥ Correct joints** (beside Mark missing joints) works the same way for joints that are present but in the wrong place:
     - Tick one or more joints (or **Select all**) and press **Start correcting →**.
     - On each frame it asks for the ticked joints in order Hip → Knee → Ankle → MTP → Toe. Click where the joint should be (or drag its marker), or press **Skip** (`S`/`Space`) if it is already right.
     - After the last ticked joint it goes to the **next frame** or the **next flagged frame** (your choice in the bar). Undo, Delete and **✓ Finish correcting & save into video** work as in marking mode.
   - **Mark reviewed** redraws the labelled video with your corrections.
   - If the labels look accurate, enter the walking range in the box under the player.
     - Step to the first frame and press **use current frame** for the start, then do the same for the end.
     - Press **Save range**, or **Save & go to analysis →**. Several non-overlapping ranges per video are allowed.
     - These ranges are the same ones shown in tab 3.
4. **Frame ranges & analysis (tab 3).**
   - Enter the start and end frame of each walking interval, using the numbers printed on the video. Both ends are included.
   - **Analyse this video** (on each row) analyses just that video's ticked ranges.
   - **Save & analyse all videos** (bottom) analyses every video of the subject together. Baseline vs Stim figures appear once both conditions have ranges.
   - The run list shows which video, or "all videos", each run covers. Either way the gait toolkit runs:
     - `gait_analysis.py` (frame-based angles and speeds)
     - 0–100 % interval curves
     - one figure page per subject
     - the ankle and MTP figures
   - Speeds are in px/s because the timestamps give the real frame times.
5. **All subjects overview.** This combines the saved ranges of every selected subject and produces the all-rats figures, the change table and the rat-level sign-flip statistics.

6. **Starting again.**
   - **Delete subject** (on the subject page) removes that rat and everything under it.
   - **Delete experiment** (top bar) removes the whole experiment.
   - You confirm by typing the name. Nothing is erased: the folder is moved to `<data folder>\_deleted\<time>_<name>`. Move it back to restore it, or empty `_deleted` to free disk space.
   - Deleting is refused while a job for it is still running.

## Files

Data folder: `settings.json → data_root`, by default `Documents\BionicsLabCut_Data`.

```
<experiment>/<subject>/profile.json, ranges.csv, analysis/<run>/
<experiment>/<subject>/Baseline|Stim/<recording>/raw/ (your files, unchanged), video.mp4, frames.csv,
        numbered.mp4, keypoints.csv, corrections.csv, labeled.mp4, status.json, log.txt
<experiment>/_overview/<run>/
```

## Settings (`settings.json`)

| key | meaning |
|---|---|
| `data_root` | where profiles, videos and results are stored |
| `dlc_python` | Python of the DeepLabCut environment (auto-labelling runs there) |
| `cuda_torch_dir` | folder with the CUDA build of PyTorch that the labelling worker loads |
| `label_workers` | recordings auto-labelled at the same time (default 2; each uses about 1.5-2 GB of GPU memory) |
| `video_workers` | conversion / drawing jobs at the same time (default 3) |
| `use_gpu` | true = CUDA decoding, NVENC encoding and CUDA labelling; false = CPU only |
| `model` | DeepLabCut project used for labelling (default: `model/hindlimb-refit4` in this folder) |
| `tracker_dir` | folder with `track_fixed_window.py`, `fixedcrop.py`, `posttrack.py` (default: `tracker/`) |
| `toolkit_dir` | gait toolkit used for the analysis (default: `gait_toolkit/`) |
| `first_frame_number` | number printed on the first frame (0, as in all earlier labelled videos; set 1 to count from 1) |
| `default_fps` | frame rate used only when a recording has no timestamps file |

## Timestamps files

The app accepts these formats:
- one value per line
- CSV, TSV or semicolon-separated files with a header (the time column is picked by name, and a frame-number column is ignored)
- mkvmerge "timecode format v2" files
- date-time strings

Units (s, ms, µs or ns) are taken from the column name, or from the size of the frame interval. The upload checks for possible dropped frames and reports them. If the video and the timestamps file don't have the same number of frames, the app warns you.

## Limits

- The model was trained on the 3840×2160 corridor side camera (warm white light).
  - Other 16:9 sizes of the same view (e.g. 1536×864) are scaled to 4K for the model. Keypoints, corrections and speeds are in the recording's own pixels.
  - For these recordings the model's input is also colour-matched to the training camera: one fixed transform per video, so the saved videos are unchanged (`--colour auto|on|off` in label_worker.py).
  - Other aspect ratios or views are refused.
  - Under very different lighting (e.g. the blue-lit 1536×864 camera), Ankle, MTP and Toe are usually found but Knee and especially Hip often are not. Review these recordings carefully.
- Labelling runs 2 recordings at a time (setting `label_workers`); the Videos tab shows progress with a time estimate. On the GPU a 143-frame 4K clip takes about 13 s (27 s on the CPU).
- If the app is closed while recordings are being converted, labelled or drawn, it queues the unfinished step again by itself the next time it starts.
