"""0-100 % curves normalised to each SELECTED INTERVAL (start_frame = 0 %, end_frame = 100 %).

  py interval_normalized.py trials.csv --out <results_folder>

This is NOT a gait cycle: the interval start/end are the frames you chose on the video,
not paw contacts, so the same % does not mean the same stride phase in different trials.
Use it to compare the overall time course of a walking bout; use mark_strides.py +
gait_analysis.py --strides for true stride-normalised curves.

Numbers come from gait_analysis.py itself (coordinates(), measure(), normalize_stride()),
so angles and speeds are identical to the frame-based results. Each interval is resampled
to 101 points (0..100 %) by linear interpolation between its own frames only (never across
missing frames or other intervals).

Aggregation: interval curves -> mean per trial -> mean per session -> mean per rat
(same equal weighting as gait_analysis.py). With >= 2 rats the bands are +-1 SD across rats
(n rats shown); with one rat the bands are +-1 SD across that rat's trials (n trials shown).

Writes <out>/interval_normalized/: interval_curves.csv, trial_curves.csv, rat_curves.csv,
interval_pct_angles.png, interval_pct_speed_px_frame.png (+ _px_s / _mm_s if available).
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gait_analysis as ga
from gait_common import rat_color

CC = ga.COND_COLOR


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    root = a.manifest.resolve().parent
    trials = pd.read_csv(a.manifest, dtype=str, keep_default_na=False)
    for c in ga.KEY:
        trials[c] = trials[c].str.strip()
    trials["condition"] = trials.condition.str.lower()
    out = a.out / "interval_normalized"; out.mkdir(parents=True, exist_ok=True)
    metrics = list(ga.JOINTS) + [f"{p}_{u}" for p in ga.POINTS for u in ("px_frame", "px_s", "mm_s")]
    rows, skipped = [], []
    for row in trials.to_dict("records"):
        ids = {k: row[k] for k in ga.KEY}
        try:
            data = ga.coordinates(row, root); timing = ga.measure(data, row)
        except (ValueError, OSError, KeyError) as e:
            skipped.append({**ids, "issue": str(e)}); continue
        for m in metrics:
            y = ga.normalize_stride(data, m, timing)
            if np.isfinite(y).any():
                rows.append(pd.DataFrame({**ids, "metric": m, "pct_interval": ga.PHASE, "value": y,
                                          "start_frame": data.index[0], "end_frame": data.index[-1]}))
    cur = pd.concat(rows, ignore_index=True); cur.to_csv(out / "interval_curves.csv", index=False)
    by = ["metric", "pct_interval"]
    trial = cur.groupby(ga.KEY[:4] + by, as_index=False).value.mean()
    session = trial.groupby(ga.KEY[:3] + by, as_index=False).value.mean()
    rat = session.groupby(ga.KEY[:2] + by, as_index=False).value.mean()
    trial.to_csv(out / "trial_curves.csv", index=False); rat.to_csv(out / "rat_curves.csv", index=False)
    n_rats = rat.rat.nunique()

    def panels(mets, ylabel, fname, title):
        mets = [m for m in mets if m in set(cur.metric)]
        if not mets:
            return
        fig, axes = plt.subplots(len(mets), 1, figsize=(9, 2.9 * len(mets)), sharex=True, squeeze=False)
        for ax, m in zip(axes[:, 0], mets):
            for cond, col in CC.items():
                if n_rats >= 2:
                    src, unit = rat[(rat.metric == m) & (rat.condition == cond)], "rat"
                else:
                    src, unit = trial[(trial.metric == m) & (trial.condition == cond)], "trial"
                if src.empty:
                    continue
                for _, g in src.groupby(["rat", "session", "trial"] if unit == "trial" else ["rat"]):
                    ax.plot(g.pct_interval, g.value, color=col, alpha=.15, lw=.7)
                s = src.groupby("pct_interval").value.agg(["mean", "std", "count"]).reindex(ga.PHASE)
                n = int(s["count"].max())
                ax.plot(ga.PHASE, s["mean"], color=col, lw=2.2, label=f"{cond} (n = {n} {unit}s)")
                ax.fill_between(ga.PHASE, s["mean"] - s["std"], s["mean"] + s["std"], color=col, alpha=.15)
            ax.set_ylabel(ylabel); ax.set_title(m.replace("_deg", " angle").replace("_", " "))
            ax.legend(fontsize=8)
        axes[-1, 0].set_xlabel("% of selected interval (start frame = 0 %, end frame = 100 %) - not a gait cycle")
        band = "+-1 SD across rats" if n_rats >= 2 else "+-1 SD across trials (one rat)"
        fig.suptitle(f"{title}\nfaint = individual {'rats' if n_rats >= 2 else 'trials'}; bold = mean, band {band}")
        ga.finish(fig, out / fname)

    def by_rat(mets, ylabel, fname, title):
        """Rat-vs-rat comparison: columns = condition; one colour per rat (mean +-1 SD across
        that rat's trials); black dashed = generalised curve (mean of the rat means)."""
        mets = [m for m in mets if m in set(cur.metric)]
        if n_rats < 2 or not mets:
            return
        rats = sorted(rat.rat.unique(), key=str.lower)
        conds = [c for c in CC if c in set(rat.condition)]
        fig, axes = plt.subplots(len(mets), len(conds), figsize=(6.5 * len(conds), 2.9 * len(mets)),
                                 sharex=True, sharey="row", squeeze=False)
        for i, m in enumerate(mets):
            for j, cond in enumerate(conds):
                ax = axes[i, j]
                for k, r in enumerate(rats):
                    src = trial[(trial.metric == m) & (trial.condition == cond) & (trial.rat == r)]
                    if src.empty:
                        continue
                    s = src.groupby("pct_interval").value.agg(["mean", "std"]).reindex(ga.PHASE)
                    nt = src.groupby(["session", "trial"]).ngroups
                    ax.plot(ga.PHASE, s["mean"], color=rat_color(r, rats), lw=2, label=f"{r} (n = {nt} trials)")
                    ax.fill_between(ga.PHASE, s["mean"] - s["std"], s["mean"] + s["std"], color=rat_color(r, rats), alpha=.15)
                g = rat[(rat.metric == m) & (rat.condition == cond)].groupby("pct_interval").value.mean().reindex(ga.PHASE)
                ax.plot(ga.PHASE, g, color="k", lw=1.8, ls="--", label=f"all rats (mean of {n_rats} rat means)")
                ax.set_title(f"{m.replace('_deg', ' angle').replace('_', ' ')} - {cond}")
                if j == 0:
                    ax.set_ylabel(ylabel)
                ax.legend(fontsize=7)
        for ax in axes[-1]:
            ax.set_xlabel("% of selected interval - not a gait cycle")
        fig.suptitle(f"{title}\ncolour = rat (mean, band +-1 SD across that rat's trials); dashed = generalised mean across rats")
        ga.finish(fig, out / fname)

    panels(list(ga.JOINTS), "degrees", "interval_pct_angles.png", "Joint angles over the selected walking interval")
    by_rat(list(ga.JOINTS), "degrees", "rat_comparison_angles.png", "Joint angles: rat vs rat")
    by_rat([f"{p}_px_frame" for p in ("ANKLE", "MTP", "TOE")], "px/frame", "rat_comparison_speed_px_frame.png",
           "Foot marker speed: rat vs rat (pixel scale; same camera resolution and frame rate assumed comparable)")
    for u, lab in (("px_frame", "px/frame"), ("px_s", "px/s"), ("mm_s", "mm/s")):
        panels([f"{p}_{u}" for p in ("ANKLE", "MTP", "TOE")], lab, f"interval_pct_speed_{u}.png",
               "Foot marker speed over the selected walking interval" + (" (pixel scale: compare within a rat)" if u != "mm_s" else ""))
    pd.DataFrame(skipped, columns=ga.KEY + ["issue"]).to_csv(out / "skipped.csv", index=False)
    print(f"{cur[ga.KEY].drop_duplicates().shape[0]} intervals -> {out}")


if __name__ == "__main__":
    main()
