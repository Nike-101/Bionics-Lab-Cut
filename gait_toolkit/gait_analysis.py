import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

POINTS = ["HIP", "KNEE", "ANKLE", "MTP", "TOE"]
JOINTS = {
    "knee_deg": ("HIP", "KNEE", "ANKLE"),
    "ankle_deg": ("KNEE", "ANKLE", "MTP"),
    "mtp_deg": ("ANKLE", "MTP", "TOE"),
}
KEY = ["rat", "condition", "session", "trial", "interval"]
XY = [f"{p}_{axis}" for p in POINTS for axis in ("x", "y")]
PHASE = np.arange(101)
COLORS = dict(zip(POINTS, ["#7136a8", "#157ab5", "#158468", "#d18a00", "#c03245"]))
COND_COLOR = {"baseline": "#2267a5", "stimulation": "#bd452d"}


def optional_positive(value, name):
    if str(value).strip() == "":
        return np.nan
    number = float(value)
    if not np.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return number


def whole_frames(values):
    numbers = pd.to_numeric(values, errors="raise")
    if not np.isfinite(numbers).all() or not (numbers == np.floor(numbers)).all():
        raise ValueError("Frame numbers must be finite integers")
    return numbers.astype("int64")


def coordinates(row, root):
    source = pd.read_csv(root / row["coords"])
    missing = set(["frame", *XY]) - set(source.columns)
    if missing:
        raise ValueError(f"Missing coordinate columns: {sorted(missing)}")
    source["frame"] = whole_frames(source["frame"])
    if source.frame.duplicated().any():
        raise ValueError("Duplicate displayed frames in coordinate CSV")
    lo, hi = int(row["start_frame"]), int(row["end_frame"])
    if hi < lo:
        raise ValueError("End frame precedes start frame")
    if source.empty or lo < source.frame.min() or hi > source.frame.max():
        raise ValueError("Selected interval extends beyond coordinate file")
    source = source.set_index("frame")
    frames = pd.RangeIndex(lo, hi + 1, name="frame")
    data = source.reindex(frames).copy()
    data["has_source_row"] = frames.isin(source.index)
    for col in XY:
        data[col] = pd.to_numeric(data[col], errors="raise").replace(
            [np.inf, -np.inf], np.nan
        )
    for point in POINTS:
        cols = [point + "_x", point + "_y"]
        data.loc[data[cols].isna().any(axis=1), cols] = np.nan
    return data


def measure(data, row):
    fps = optional_positive(row.get("acquisition_fps", ""), "acquisition_fps")
    scale = optional_positive(row.get("mm_per_px", ""), "mm_per_px")
    if "time_s" in data and data.time_s.notna().any():
        time = pd.to_numeric(data.time_s, errors="raise")
        known = time.dropna().to_numpy()
        if not np.isfinite(known).all() or np.any(np.diff(known) <= 0):
            raise ValueError("Acquisition timestamps must increase within the interval")
        data["time_s"] = time
        dt = time.diff()
        timing = "timestamps"
    elif np.isfinite(fps):
        data["time_s"] = (data.index - data.index[0]) / fps
        dt = data.time_s.diff()
        timing = "acquisition_fps"
    else:
        dt = pd.Series(np.nan, index=data.index)
        timing = "frames_only"

    for point in POINTS:
        dx = data[point + "_x"].diff()
        dy = data[point + "_y"].diff()
        data[point + "_px_frame"] = np.hypot(dx, dy)
        data[point + "_px_s"] = data[point + "_px_frame"] / dt
        data[point + "_mm_s"] = data[point + "_px_s"] * scale

    def xy(point):
        return data[[point + "_x", point + "_y"]].to_numpy()

    for name, (a, b, c) in JOINTS.items():
        u, v = xy(a) - xy(b), xy(c) - xy(b)
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        dot = np.sum(u * v, axis=1)
        angles = np.degrees(np.arctan2(np.abs(cross), dot))
        valid = (np.linalg.norm(u, axis=1) > 1e-8) & (
            np.linalg.norm(v, axis=1) > 1e-8
        )
        data[name] = np.where(valid, angles, np.nan)
    return timing


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def interval_plots(data, folder, title):
    fig, ax = plt.subplots(figsize=(8, 5))
    for p in POINTS:
        ax.plot(data[p + "_x"], data[p + "_y"], ".", ms=2,
                color=COLORS[p], label=p)
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="box")
    ax.set(xlabel="Image x (px)", ylabel="Image y (px)", title=title)
    ax.legend()
    finish(fig, folder / "trajectory.png")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, axis in zip(axes, ["x", "y"]):
        for p in POINTS:
            ax.plot(data.index, data[f"{p}_{axis}"], lw=1,
                    color=COLORS[p], label=p)
        ax.set_ylabel(f"{axis} position (px)")
    axes[0].legend(ncol=5)
    axes[-1].set_xlabel("Displayed frame")
    fig.suptitle(title)
    finish(fig, folder / "positions.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    for col in JOINTS:
        ax.plot(data.index, data[col], label=col.replace("_deg", ""), lw=1)
    ax.set(xlabel="Displayed frame", ylabel="Included angle (degrees)", title=title)
    ax.legend()
    finish(fig, folder / "joint_angles.png")

    for suffix, unit in [("px_frame", "px/frame"), ("px_s", "px/s"), ("mm_s", "mm/s")]:
        if not any(data[f"{p}_{suffix}"].notna().any() for p in POINTS):
            continue
        fig, ax = plt.subplots(figsize=(10, 4))
        for p in POINTS:
            ax.plot(data.index, data[f"{p}_{suffix}"], lw=1,
                    color=COLORS[p], label=p)
        ax.set(xlabel="Displayed frame", ylabel=f"Marker speed ({unit})", title=title)
        ax.legend(ncol=5)
        finish(fig, folder / f"speed_{suffix}.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    steps = [data[p + "_px_frame"].dropna().to_numpy() for p in POINTS]
    pooled = np.concatenate(steps)
    if pooled.size:
        bins = np.histogram_bin_edges(pooled, bins=40)
        for p, values in zip(POINTS, steps):
            ax.hist(values, bins=bins, histtype="step", color=COLORS[p], label=p)
        ax.legend()
    ax.set(xlabel="2-D displacement between successive frames (px)",
           ylabel="Count", title=title)
    finish(fig, folder / "displacement_histogram.png")

    conf = [p for p in POINTS if p + "_confidence" in data]
    if conf:
        fig, ax = plt.subplots(figsize=(10, 4))
        for p in conf:
            ax.plot(data.index, pd.to_numeric(data[p + "_confidence"]),
                    color=COLORS[p], label=p, lw=1)
        ax.set(xlabel="Displayed frame", ylabel="Tracker confidence", title=title)
        ax.legend()
        finish(fig, folder / "confidence.png")


def normalize_stride(segment, metric, timing):
    # Invalid samples divide the curve into separate runs.
    if timing == "frames_only":
        t = segment.index.to_numpy(dtype=float)
    else:
        t = segment.time_s.to_numpy(dtype=float)
    out = np.full(101, np.nan)
    if not np.isfinite(t[[0, -1]]).all() or t[-1] <= t[0]:
        return out
    phase = 100 * (t - t[0]) / (t[-1] - t[0])
    y = segment[metric].to_numpy(dtype=float)
    indices = np.flatnonzero(np.isfinite(y) & np.isfinite(phase))
    for run in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if len(run) == 1:
            out[np.isclose(PHASE, phase[run[0]], atol=1e-8, rtol=0)] = y[run[0]]
        elif len(run) >= 2:
            keep = (PHASE >= phase[run[0]]) & (PHASE <= phase[run[-1]])
            out[keep] = np.interp(PHASE[keep], phase[run], y[run])
    return out


def group_cycles(curves, out):
    data = pd.concat(curves, ignore_index=True)
    data.to_csv(out / "stride_curves.csv", index=False)
    by = ["metric", "phase_pct"]
    # Each trial gives equal weight to its accepted strides.
    trial = data.groupby(KEY[:4] + by, as_index=False).value.mean()
    session = trial.groupby(KEY[:3] + by, as_index=False).value.mean()
    rat = session.groupby(KEY[:2] + by, as_index=False).value.mean()
    trial.to_csv(out / "trial_phase_curves.csv", index=False)
    rat.to_csv(out / "rat_phase_curves.csv", index=False)
    paired = rat.pivot(index=["rat", *by], columns="condition", values="value")
    paired = paired.reindex(columns=["baseline", "stimulation"]).dropna()
    if paired.empty:
        return
    paired = paired.reset_index().melt(
        id_vars=["rat", *by], var_name="condition", value_name="value"
    )
    summary = paired.groupby(["condition", *by]).value.agg(
        mean="mean", sd="std", n_rats="count"
    ).reset_index()
    summary.to_csv(out / "group_phase_curves.csv", index=False)

    def panels(metrics, ylabel, filename):
        fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 3 * len(metrics)),
                                 sharex=True, squeeze=False)
        for ax, metric in zip(axes[:, 0], metrics):
            for condition, color in COND_COLOR.items():
                part = paired[(paired.metric == metric) & (paired.condition == condition)]
                for _, one in part.groupby("rat"):
                    vals = one.set_index("phase_pct").value.reindex(PHASE)
                    ax.plot(PHASE, vals, color=color, alpha=.2, lw=.8)
                one = summary[(summary.metric == metric) &
                              (summary.condition == condition)].set_index("phase_pct")
                one = one.reindex(PHASE)
                mean, sd = one["mean"].to_numpy(), one["sd"].to_numpy()
                ax.plot(PHASE, mean, label=condition, color=color, lw=2)
                ax.fill_between(PHASE, mean - sd, mean + sd, color=color, alpha=.13)
            ax.set(title=metric, ylabel=ylabel)
        axes[0, 0].legend()
        axes[-1, 0].set_xlabel("Stride phase (%), same-paw contact to next contact")
        fig.suptitle("Individual rats and paired group means with ±1 SD across rats")
        finish(fig, out / filename)

    panels(list(JOINTS), "Degrees", "group_gait_angles.png")
    calibrated = [p + "_mm_s" for p in POINTS if p + "_mm_s" in set(paired.metric)]
    if calibrated:
        panels(calibrated, "mm/s", "group_gait_speed.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--strides", type=Path)
    parser.add_argument("--out", type=Path, default=Path("gait_results"))
    args = parser.parse_args()
    root = args.manifest.resolve().parent
    trials = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    required = set(KEY + ["video", "coords", "start_frame", "end_frame"])
    if required - set(trials):
        raise ValueError(f"Missing manifest columns: {sorted(required - set(trials))}")
    for col in KEY:
        trials[col] = trials[col].str.strip()
    trials["condition"] = trials.condition.str.lower()
    if trials.duplicated(KEY).any():
        raise ValueError("Duplicate interval identifiers in manifest")
    contacts = pd.DataFrame(columns=KEY + ["start_contact_frame", "next_contact_frame"])
    if args.strides:
        contacts = pd.read_csv(args.strides, dtype=str, keep_default_na=False)
        for col in KEY:
            contacts[col] = contacts[col].str.strip()
        contacts["condition"] = contacts.condition.str.lower()
        unmatched = contacts.merge(trials[KEY], on=KEY, how="left", indicator=True)
        if (unmatched["_merge"] == "left_only").any():
            raise ValueError("Some stride identifiers do not match the manifest")
    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    summaries, curves, issues, inventory = [], [], [], []
    used_ranges = {}
    for number, row in enumerate(trials.to_dict("records"), start=1):
        ids = {k: row[k] for k in KEY}
        try:
            if not all(ids.values()) or row["condition"] not in COND_COLOR:
                raise ValueError("Incomplete identifiers or unknown condition")
            if not row["coords"] or not row["start_frame"] or not row["end_frame"]:
                raise ValueError("Coordinate path or frame range is incomplete")
            data = coordinates(row, root)
            source_id = (root / row["coords"]).resolve()
            lo, hi = data.index[0], data.index[-1]
            if any(lo <= b and a <= hi for a, b in used_ranges.get(source_id, [])):
                raise ValueError("Interval overlaps a previously analyzed interval")
            timing = measure(data, row)
            folder = out / f"interval_{number:04d}"
            folder.mkdir()
            title = " / ".join(ids.values())
            data.assign(**ids).to_csv(folder / "frame_measurements.csv")
            interval_plots(data, folder, title)
            used_ranges.setdefault(source_id, []).append((lo, hi))
            inventory.append({**row, "folder": folder.name, "timing": timing,
                              "selected_frames": len(data),
                              "missing_rows": int((~data.has_source_row).sum())})
        except (ValueError, OSError, KeyError) as exc:
            issues.append({**ids, "issue": str(exc)})
            continue

        metrics = list(JOINTS) + [
            f"{p}_{u}" for p in POINTS for u in ["px_frame", "px_s", "mm_s"]
        ]
        for metric in metrics:
            vals = data[metric].dropna()
            summaries.append({**ids, "metric": metric, "n_valid": len(vals),
                              "mean": vals.mean(), "sd": vals.std(),
                              "median": vals.median(), "min": vals.min(),
                              "max": vals.max(), "range": vals.max() - vals.min()})

        selected = contacts
        for k in KEY:
            selected = selected[selected[k] == ids[k]]
        accepted = []
        for stride_id, event in selected.iterrows():
            try:
                a, b = whole_frames(pd.Series([
                    event["start_contact_frame"], event["next_contact_frame"]
                ])).tolist()
                if not lo <= a < b <= hi:
                    raise ValueError("Stride outside interval or reversed")
                if any(a < stop and start < b for start, stop in accepted):
                    raise ValueError("Overlapping or duplicate stride")
                accepted.append((a, b))
                segment = data.loc[a:b]
                for metric in metrics:
                    y = normalize_stride(segment, metric, timing)
                    if np.isfinite(y).any():
                        curves.append(pd.DataFrame({
                            **ids, "stride_id": stride_id, "first_contact": a,
                            "next_contact": b, "metric": metric,
                            "phase_pct": PHASE, "value": y
                        }))
            except ValueError as exc:
                issues.append({**ids, "stride_row": stride_id, "issue": str(exc)})

    pd.DataFrame(inventory).to_csv(out / "processed_intervals.csv", index=False)
    pd.DataFrame(issues, columns=KEY + ["stride_row", "issue"]).to_csv(
        out / "review_log.csv", index=False)
    if summaries:
        summary = pd.DataFrame(summaries)
        summary.to_csv(out / "interval_summary.csv", index=False)
        # Pool valid frames within a trial, then equally weight trials and sessions.
        summary["total"] = summary["mean"].fillna(0) * summary.n_valid
        trial = summary.groupby(KEY[:4] + ["metric"])[["total", "n_valid"]].sum()
        trial["value"] = trial.total / trial.n_valid.replace(0, np.nan)
        trial.to_csv(out / "trial_means.csv")
        session = trial.reset_index().groupby(KEY[:3] + ["metric"]).value.mean()
        rat = session.reset_index().groupby(KEY[:2] + ["metric"]).value.mean()
        rat.to_csv(out / "rat_condition_means.csv")
        pairs = rat.unstack("condition").reindex(columns=list(COND_COLOR)).dropna()
        pairs["stim_minus_base"] = pairs.stimulation - pairs.baseline
        pairs.to_csv(out / "paired_changes.csv")
        for metric, sub in pairs.reset_index().groupby("metric"):
            if metric.endswith(("px_frame", "px_s")):
                continue  # Pixel scales can differ across recordings.
            fig, ax = plt.subplots(figsize=(5, 4))
            for _, r in sub.iterrows():
                ax.plot([0, 1], [r.baseline, r.stimulation], "o-", label=r.rat)
            ax.set_xticks([0, 1], ["Baseline", "Stimulation"])
            ax.set_ylabel(metric)
            ax.set_title("Paired rat means")
            ax.legend()
            finish(fig, out / f"paired_{metric}.png")
    if curves:
        group_cycles(curves, out)
    print(f"Processed {len(inventory)} of {len(trials)} intervals. Results: {out.resolve()}")
    print("See review_log.csv for incomplete intervals or rejected strides.")


if __name__ == "__main__":
    main()
