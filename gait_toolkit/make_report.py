"""Extra plots, stride review and README report for one gait_analysis.py results folder.

  py make_report.py <results_folder> trials.csv [--strides strides.csv]

Adds to the results folder (never changes gait_analysis.py output):
  per_rat_<rat>.png            each rat's trial-level values per condition, in native units
                               (angles in degrees; speeds in px/frame, and px/s / mm/s when
                               available) - pixel speeds are compared only within a rat
  overview.png                 rat-level baseline vs stimulation for the three angles and the
                               within-rat change of ANKLE/MTP/TOE speed (px/frame)
  stride_review.csv            per interval: contacts marked, strides accepted / rejected, reasons
  phase_coverage.csv/.png      number of rats contributing at each phase per metric (if strides)
  README_report.md             run settings, provenance, frame mapping, calibration, contacts,
                               missing data and a caption for every graph
"""
import argparse, json, sys
from pathlib import Path
from datetime import datetime
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_common import KEY, POINTS, read_trials, resolve, load_mapping

CC = {"baseline": "#2267a5", "stimulation": "#bd452d"}
ANG = ["knee_deg", "ankle_deg", "mtp_deg"]


def per_rat(R, tm):
    files = []
    speed_units = [u for u in ("px_frame", "px_s", "mm_s") if tm[tm.metric.str.endswith(u)].value.notna().any()]
    mets = ANG + [f"{p}_{u}" for u in speed_units for p in ("ANKLE", "MTP", "TOE")]
    for rat, g in tm.groupby("rat"):
        fig, axes = plt.subplots(1, len(mets), figsize=(2.3 * len(mets), 3.6), squeeze=False)
        for ax, m in zip(axes[0], mets):
            for xi, c in enumerate(["baseline", "stimulation"]):
                v = g[(g.metric == m) & (g.condition == c)].value.dropna()
                ax.scatter(np.full(len(v), xi) + np.random.default_rng(0).uniform(-.12, .12, len(v)), v, s=12, color=CC[c], alpha=.6)
                if len(v):
                    ax.hlines(v.mean(), xi - .25, xi + .25, color="k", lw=2)
            unit = "deg" if m.endswith("deg") else m.split("_", 1)[1].replace("_", "/").replace("px/frame", "px/frame")
            ax.set_xticks([0, 1], ["base", "stim"]); ax.set_title(m.replace("_deg", " angle").replace("_", " "), fontsize=9); ax.set_ylabel(unit, fontsize=8)
        fig.suptitle(f"{rat}: trial means (dots) and mean of trials (bar); pixel speeds are this rat's camera scale only")
        fig.tight_layout(); f = R / f"per_rat_{rat}.png"; fig.savefig(f, dpi=150); plt.close(fig); files.append(f.name)
    return files


def overview(R, rat):
    pv = rat.pivot_table(index=["rat", "metric"], columns="condition", values="value")
    mets = ANG + ["ANKLE_px_frame", "MTP_px_frame", "TOE_px_frame"]
    fig, axes = plt.subplots(1, len(mets), figsize=(2.4 * len(mets), 3.6))
    for ax, m in zip(axes, mets):
        sub = pv.xs(m, level="metric") if m in pv.index.get_level_values("metric") else pd.DataFrame()
        sub = sub.reindex(columns=["baseline", "stimulation"])
        if m.endswith("deg"):
            for r, v in sub.iterrows():
                ax.plot([0, 1], v.values, "o-", label=r)
            ax.set_xticks([0, 1], ["base", "stim"]); ax.set_ylabel("deg")
        else:   # within-rat relative change: scale-free
            ch = (sub.stimulation / sub.baseline - 1) * 100
            ax.bar(range(len(ch)), ch.values, color="#888"); ax.axhline(0, color="k", lw=.8)
            ax.set_xticks(range(len(ch)), ch.index, rotation=45, fontsize=7); ax.set_ylabel("% change in px/frame (within rat)")
        ax.set_title(m.replace("_deg", " angle").replace("_", " "), fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle("Rat-level baseline vs stimulation (angles) and within-rat % change of foot speed")
    fig.tight_layout(); fig.savefig(R / "overview.png", dpi=150); plt.close(fig)


def stride_review(R, trials, strides):
    log = pd.read_csv(R / "review_log.csv", dtype=str, keep_default_na=False)
    curves = R / "stride_curves.csv"
    acc = pd.read_csv(curves, dtype=str)[KEY + ["stride_id"]].drop_duplicates() if curves.exists() else pd.DataFrame(columns=KEY + ["stride_id"])
    st = pd.read_csv(strides, dtype=str, keep_default_na=False) if strides and Path(strides).exists() else pd.DataFrame(columns=KEY)
    rows = []
    for _, t in trials.iterrows():
        k = {c: t[c] for c in KEY}
        m = lambda d: np.all([d[c].astype(str) == str(k[c]) for c in KEY], axis=0) if len(d) else np.zeros(0, bool)
        n_marked = int(m(st).sum()) if len(st) else 0
        n_acc = int(m(acc).sum()) if len(acc) else 0
        rej = log[m(log) & (log.get("stride_row", "") != "")] if len(log) else log
        rows.append(dict(**k, strides_marked=n_marked, strides_accepted=n_acc, strides_rejected=len(rej),
                         reasons="; ".join(rej.issue) if len(rej) else ""))
    d = pd.DataFrame(rows); d.to_csv(R / "stride_review.csv", index=False); return d


def coverage(R):
    f = R / "rat_phase_curves.csv"
    if not f.exists():
        return None
    rc = pd.read_csv(f)
    cov = rc[rc.value.notna()].groupby(["metric", "condition", "phase_pct"]).rat.nunique().rename("n_rats").reset_index()
    cov.to_csv(R / "phase_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for (m, c), g in cov[cov.metric.isin(ANG)].groupby(["metric", "condition"]):
        ax.step(g.phase_pct, g.n_rats, where="mid", color=CC[c], alpha=.7, label=f"{m} {c}")
    ax.set(xlabel="Stride phase (%)", ylabel="Rats with data", title="Rats contributing at each phase (low = thin coverage)")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(R / "phase_coverage.png", dpi=150); plt.close(fig)
    return cov


CAPTIONS = {
    "trajectory.png": "Image-plane positions of HIP, KNEE, ANKLE, MTP and TOE for every frame of the interval (original image px; y axis inverted so up is up on screen; image y increases downward).",
    "positions.png": "x (top) and y (bottom) image position of each marker vs displayed frame number (px). Blank stretches are frames where the marker was not available.",
    "joint_angles.png": "2-D included angles vs displayed frame: knee = HIP-KNEE-ANKLE at KNEE, ankle = KNEE-ANKLE-MTP at ANKLE, mtp = ANKLE-MTP-TOE at MTP (degrees, 180 = straight). Projected angles, not 3-D anatomy; no hip joint angle (no pelvis reference).",
    "speed_px_frame.png": "Marker speed = Euclidean displacement between successive displayed frames, in px/frame (no timing assumption).",
    "speed_px_s.png": "Marker speed in px/s = px/frame divided by the frame interval from acquisition timestamps or acquisition_fps.",
    "speed_mm_s.png": "Marker speed in mm/s = px/s x mm_per_px (only when a calibration was supplied).",
    "displacement_histogram.png": "Distribution of the 2-D Euclidean step displacement between successive frames for each marker (px). Not a speed trend; long right tails flag possible tracking jumps to check on the video.",
    "confidence.png": "Tracker likelihood per marker, as exported by the tracker (not computed here).",
}


def report(R, tpath, trials, strides, review, cov, files):
    pi = pd.read_csv(R / "processed_intervals.csv", dtype=str) if (R / "processed_intervals.csv").exists() else pd.DataFrame()
    log = pd.read_csv(R / "review_log.csv", dtype=str, keep_default_na=False)
    root = Path(tpath).resolve().parent
    mrep = root / "frame_mapping_report.csv"; mr = pd.read_csv(mrep) if mrep.exists() else pd.DataFrame()
    L = [f"# Gait analysis report", f"Generated {datetime.now():%Y-%m-%d %H:%M} from `{R.name}`.", "",
         "## Run settings", f"- manifest: `{Path(tpath).resolve()}`  ({len(trials)} intervals listed, {len(pi)} processed)",
         f"- strides: `{strides}`" if strides else "- strides: none supplied (frame-based outputs only; no 0-100% gait plots)",
         f"- timing used: {', '.join(sorted(pi.timing.unique())) if len(pi) else '-'}  (frames_only = no acquisition FPS or timestamps: speeds in px/frame only)",
         f"- calibration (mm_per_px): {'given for ' + str((trials.mm_per_px != '').sum()) + ' rows' if (trials.mm_per_px != '').any() else 'none -> no mm/s values'}",
         f"- acquisition_fps: {sorted(set(trials.acquisition_fps) - {''}) or 'not given -> no px/s values'}",
         "- numerical core: gait_analysis.py (unchanged reference code). Trial value = all valid frames of the trial pooled; session = mean of trials; rat = mean of sessions; group = mean over rats with both conditions.",
         "", "## Input provenance and frame mapping"]
    if len(mr):
        L += [f"- mapping status counts: {mr.mapping.value_counts().to_dict()} (see frame_mapping_report.csv; QC montages in qc/)",
              f"- blank (missing) marker-frames inside intervals: " + ", ".join(f"{p} {int(mr[p + '_blank'].sum())}" for p in POINTS),
              f"- gap-filled marker-frames (tracker short-gap fill, <=5 frames): " + ", ".join(f"{p} {int(mr[p + '_gapfill'].sum())}" for p in POINTS),
              f"- manual corrections inside intervals: {int(mr.manual.sum())} marker-frames"]
    L += ["", "| rat | condition | session | trial | interval | frames | video | coords |", "|---|---|---|---|---|---|---|---|"]
    for _, r in trials.iterrows():
        L.append(f"| {r.rat} | {r.condition} | {r.session} | {r.trial} | {r.interval} | {r.start_frame}-{r.end_frame} | {r.video} | {r.coords} |")
    L += ["", "## Contacts and strides"]
    if strides:
        L += [f"- strides marked: {int(review.strides_marked.sum())}, accepted: {int(review.strides_accepted.sum())}, rejected: {int(review.strides_rejected.sum())} (stride_review.csv)"]
        if cov is not None and len(cov):
            low = cov[cov.n_rats < cov.n_rats.max()]
            L.append(f"- phases with fewer rats than the maximum: {len(low)} metric-phase points (phase_coverage.csv/.png)")
    else:
        L.append("- none marked yet. Run mark_strides.py, then rerun with --strides.")
    L += ["", "## Intervals not processed / rejected strides"]
    L += [f"- {' / '.join(str(r[k]) for k in KEY)}: {r.issue}" for _, r in log.iterrows()] or ["- none"]
    L += ["", "## Where to find each output", "Per interval (folder `interval_NNNN`, listed in processed_intervals.csv):"]
    L += [f"- `{k}`: {v}" for k, v in CAPTIONS.items()]
    L += ["- `frame_measurements.csv`: the frame table behind every plot (coordinates, *_px_frame, *_px_s, *_mm_s, angles).",
          "", "Run level:",
          "- interval_summary.csv / trial_means.csv / rat_condition_means.csv / paired_changes.csv: summaries at each level.",
          "- paired_<metric>.png: each rat's baseline and stimulation mean (angles and mm/s only; pixel speeds are not compared across rats).",
          "- per_rat_<rat>.png: trial-level values per condition in native units, including px/frame speeds (within-rat only).",
          "- overview.png: rat-level angles and within-rat % change of foot speed.",
          "- group_gait_angles.png / group_gait_speed.png: 0-100% stride curves (individual rats faint, paired mean +-1 SD across rats); only with strides.",
          "- statistical_results.csv: from gait_stats.py (exact sign-flip test across rats, Holm-corrected), if run.",
          "", "## Limitations", "- 2-D projected angles from one side camera; marker positions on fur shift relative to bone.",
          "- Pixel speeds depend on camera distance/zoom: compare within a rat, or calibrate (mm_per_px).",
          "- With <=5 rats an exact sign-flip test cannot reach p<0.05 (smallest p = 0.0625 at n=5); report paired changes and effect sizes."]
    (R / "README_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results"); ap.add_argument("trials"); ap.add_argument("--strides")
    a = ap.parse_args(); R = Path(a.results); trials = read_trials(a.trials)
    tm = pd.read_csv(R / "trial_means.csv"); rat = pd.read_csv(R / "rat_condition_means.csv")
    files = per_rat(R, tm); overview(R, rat)
    review = stride_review(R, trials, a.strides); cov = coverage(R)
    report(R, a.trials, trials, a.strides, review, cov, files)
    print("report:", R / "README_report.md")
