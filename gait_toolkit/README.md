# Gait toolkit (local, no GPU, no DeepLabCut)

Everything runs on your PC from the tracker's coordinate exports and the videos.
Nothing is uploaded. Source recordings and coordinate exports are only read, never changed.

## Install (once)

```
py -m pip install numpy pandas matplotlib opencv-python
```

Or double-click `run_gait.cmd` and pick a step from the menu.

The viewers (make_trials, mark_strides, recover_overlay, frame_viewer) need **opencv-python** (with windows), not opencv-python-headless. On the lab PC the DeepLabCut environment has the headless build and its Tkinter is blocked by Windows Application Control, so use `%USERPROFILE%\gems_motion_venv\Scripts\python.exe`. run_gait.cmd picks it automatically when it exists. Results are identical in both environments.

## Workflow

| Step | Command | What it does |
|---|---|---|
| 1 | `py make_trials.py` | Choose the recordings folder. Writes `trials.csv` (one row per video; `session` = folder path so equal file names stay distinct) and opens an editor. Fill in rat, condition (`baseline`/`stimulation`), start_frame/end_frame = the numbers printed on the labelled video (inclusive). **Add interval** gives a second non-overlapping interval of the same video. **Preview video** steps through frames. |
| 2 | `py adapt_coords.py trials.csv` | Converts each `tracker_export` into `coords/<session>/<trial>.csv` (columns `frame,HIP_x,...,TOE_y`, plus `*_confidence` and `*_source`), fills the `coords` column, checks the printed frame counter against the decoded frame at start / middle / end of every interval (`frame_mapping_report.csv`, `*.frame_mapping.json`) and saves QC montages in `qc/`. Missing joints stay blank, never 0. |
| 2b | `py recover_overlay.py labeled.mp4 --out coords/s/t.csv --start A --end B` | Only if no coordinate export exists: click each named marker (1-5 selects it). Clicks snap to the drawn marker's centre, `t` carries markers over from the previous frame by template matching, `x` leaves a marker blank. The frame counter and any `--mask` regions are ignored. Points are tagged `overlay_recovery` / `manual_correction` and are approximate. |
| 3 | `py gait_analysis.py trials.csv --out results` | Frame-based analysis: no contacts needed. A fresh timestamped folder is created every run. |
| 3b | `py interval_normalized.py trials.csv --out results\<run>` | 0-100 % of each selected interval (start frame = 0 %, end frame = 100 %) for angles and foot speeds, using gait_analysis.py's own functions. With 2+ rats also `rat_comparison_*.png` (one colour per rat, dashed = generalised mean across rats). Not a gait cycle; needs no contacts. |
| 4 | `py mark_strides.py trials.csv --strides strides.csv` | Step frame by frame (`a`/`d`), press `c` at every contact of the tracked paw, `s` where you could not see a contact. Successive contacts become rows of `strides.csv`; a stride spanning an `s` is excluded. |
| 5 | `py gait_analysis.py trials.csv --strides strides.csv --out results` | Adds the 0-100 % stride curves. |
| 6 | `py gait_stats.py results\<run>` then `py make_report.py results\<run> trials.csv --strides strides.csv` | Rat-level paired statistics, per-rat native-unit plots, stride review, phase coverage and `README_report.md`. |
| 6b | `py add_reported_rat.py results\<run> reported.csv` | Adds rats that exist only as reported summary values (e.g. Ekko from his slides) to the rat-level paired test: mean, peak, min and range of motion per joint, exact sign-flip with Holm, with and without the reported rat. Reported rats are flagged (different pipeline). |
| 6c | `py make_stepwise.py results\<run> [--reported reported.csv]` | One page per rat (average step, one dot per step, within-rat Mann-Whitney) and all rats together (generalised curves, paired rat-level changes, change table). |

## Input formats

**trials.csv**: `rat,condition,session,trial,interval,video,coords,start_frame,end_frame,acquisition_fps,mm_per_px`.
It also takes optional `labeled_video` (the tracker's MP4 with the printed counter) and `tracker_export`.
Paths may be relative to trials.csv.

- `acquisition_fps` is the camera's recording rate, which can differ from the MP4 playback rate. Leave it blank if you don't know it; speeds are then reported in px/frame only.
- `mm_per_px` is a calibration. Leave it blank if you have none, and no mm/s values are produced.

**Coordinates**: `frame` is the displayed frame number. Coordinates are original-image px, with x to the right and y downward. Unavailable landmarks are blank.

**strides.csv**: `rat,condition,session,trial,interval,start_contact_frame,next_contact_frame`, one reviewed stride per row, both contacts inside the interval.

## Outputs per interval (`results/<run>/interval_NNNN/`)

- `trajectory.png`: the five markers in the image plane (px).
- `positions.png`: x and y vs displayed frame (px).
- `joint_angles.png`: knee (HIP-KNEE-ANKLE), ankle (KNEE-ANKLE-MTP) and MTP (ANKLE-MTP-TOE) 2-D included angles, in degrees.
- `speed_px_frame.png`, always present. `speed_px_s.png` only with acquisition_fps or time_s, and `speed_mm_s.png` only with mm_per_px.
- `displacement_histogram.png`: Euclidean step displacement between successive frames, in px. It is a QC distribution, not a speed trend.
- `confidence.png`, only if the export has tracker likelihoods.
- `frame_measurements.csv`: the frame table behind every plot.

There is no hip joint angle: the landmarks give no pelvis reference.

## Statistics

The rat is the replicate. `gait_stats.py` uses an exact two-sided sign-flip test of the mean paired change across rats, enumerating all sign assignments, with Holm correction across the prespecified outcomes. With five rats the smallest possible p is 0.0625, so the paired changes and effect sizes are the main result.
