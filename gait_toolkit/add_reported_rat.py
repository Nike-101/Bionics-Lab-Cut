"""Rat-level paired comparison including rats whose results exist only as REPORTED summary
values (e.g. Ekko, from Ekko_gait_stimulation.pptx), not as coordinates.

  py add_reported_rat.py results\\<run> reported.csv

For the rats analysed here, per-interval summaries come from each interval's
frame_measurements.csv (written by gait_analysis.py):
  <joint>_deg               mean angle over the interval's valid frames (frame-weighted per
                            trial, exactly as gait_analysis.py)
  <joint>_peak / _min / _rom  max, min and max-min of the angle within the interval
aggregated interval -> trial -> session -> rat (equal weighting, as gait_analysis.py).
The reported rat's values are used as given (one value per rat x condition x metric). They
were produced by a different pipeline, so they are flagged in every output.

Statistics: exact two-sided sign-flip test of the mean paired change across rats (all 2^n
sign assignments), Holm-corrected within each family:
  primary   = knee_deg, ankle_deg, mtp_deg (mean angles)
  secondary = peak, min, range of motion for each joint (9 outcomes)
With 5 rats the smallest possible p is 0.0625. Results with and without the reported rat are
both written so its influence is visible.

Writes <run>/with_reported/: rat_values.csv, paired_changes.csv, stats_with_reported.csv,
paired_primary.png, paired_secondary.png
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_stats import sign_flip, holm
from gait_common import rat_color

KEY = ["rat", "condition", "session", "trial", "interval"]
J = ["knee", "ankle", "mtp"]
PRIMARY = [f"{j}_deg" for j in J]
SECONDARY = [f"{j}_{s}" for j in J for s in ("peak", "min", "rom")]
FAMILY = {"primary": "primary: mean angle over the step",
          "secondary": "secondary: peak, minimum, range of motion"}


def own_rats(run):
    pi = pd.read_csv(run / "processed_intervals.csv", dtype=str, keep_default_na=False)
    rows = []
    for r in pi.itertuples():
        fm = pd.read_csv(run / r.folder / "frame_measurements.csv")
        rec = {k: getattr(r, k) for k in KEY}
        for j in J:
            a = fm[f"{j}_deg"].dropna()
            rec[f"{j}_sum"], rec[f"{j}_n"] = a.sum(), len(a)
            rec[f"{j}_peak"] = a.max() if len(a) else np.nan
            rec[f"{j}_min"] = a.min() if len(a) else np.nan
            rec[f"{j}_rom"] = rec[f"{j}_peak"] - rec[f"{j}_min"]
        rows.append(rec)
    d = pd.DataFrame(rows)
    agg = {**{f"{j}_{s}": "sum" for j in J for s in ("sum", "n")}, **{m: "mean" for m in SECONDARY}}
    trial = d.groupby(KEY[:4], as_index=False).agg(agg)
    for j in J:
        trial[f"{j}_deg"] = trial[f"{j}_sum"] / trial[f"{j}_n"].replace(0, np.nan)
    ms = PRIMARY + SECONDARY
    session = trial.groupby(KEY[:3], as_index=False)[ms].mean()
    rat = session.groupby(KEY[:2], as_index=False)[ms].mean()
    n = trial.groupby(KEY[:2]).size().rename("n_steps").reset_index()
    rat = rat.merge(n).melt(["rat", "condition", "n_steps"], ms, var_name="metric")
    rat["source"] = "computed here (gait_analysis.py frame_measurements)"
    return rat


def stats(vals, metrics, family):
    w = vals[vals.metric.isin(metrics)].pivot_table(index=["metric", "rat"], columns="condition", values="value").dropna()
    w["change"] = w["stimulation"] - w["baseline"]
    out = []
    for m in metrics:
        if m not in w.index.get_level_values(0):
            continue
        c = w.loc[m, "change"]; p, n = sign_flip(c.values)
        out.append(dict(family=family, outcome=m, n_rats=len(c), n_nonzero=n,
                        mean_baseline=w.loc[m, "baseline"].mean(), mean_stimulation=w.loc[m, "stimulation"].mean(),
                        mean_change=c.mean(), sd_change=c.std(ddof=1),
                        dz=c.mean() / c.std(ddof=1) if len(c) > 1 else np.nan,
                        n_same_direction=f"{int(max((c > 0).sum(), (c < 0).sum()))}/{len(c)}",
                        min_possible_p=2 / 2 ** len(c), p_signflip=p,
                        per_rat_change="; ".join(f"{r}: {v:+.1f}" for r, v in c.items())))
    o = pd.DataFrame(out); o["p_holm"] = holm(o.p_signflip.values)
    return o, w.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path); ap.add_argument("reported", type=Path)
    a = ap.parse_args()
    out = a.run / "with_reported"; out.mkdir(exist_ok=True)
    rep = pd.read_csv(a.reported); reported = sorted(rep.rat.unique())
    vals = pd.concat([own_rats(a.run), rep[["rat", "condition", "metric", "value", "n_steps", "source"]]], ignore_index=True)
    vals.to_csv(out / "rat_values.csv", index=False)
    res, changes = [], []
    for label, v in (("all rats (incl. reported)", vals), ("tracked rats only", vals[~vals.rat.isin(reported)])):
        for fam, ms in (("primary", PRIMARY), ("secondary", SECONDARY)):
            o, w = stats(v, ms, fam); o.insert(0, "rats", label); res.append(o)
            if label.startswith("all"):
                changes.append(w)
    res = pd.concat(res, ignore_index=True)
    res["note"] = (", ".join(reported) + ": reported values from a different pipeline (120 fps, likelihood >= 0.6, "
                   "3-frame median, hand-picked single-step windows). Other rats: this toolkit, 30 fps MP4, selected intervals.")
    res.to_csv(out / "stats_with_reported.csv", index=False)
    pd.concat(changes).to_csv(out / "paired_changes.csv", index=False)

    rats = sorted(vals.rat.unique(), key=str.lower)
    r_all = res[res.rats.str.startswith("all")].set_index("outcome")
    for fam, ms in (("primary", PRIMARY), ("secondary", SECONDARY)):
        nc = 3; nr = int(np.ceil(len(ms) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.7 * nr), squeeze=False)
        for ax, m in zip(axes.flat, ms):
            for k, r in enumerate(rats):
                s = vals[(vals.metric == m) & (vals.rat == r)].set_index("condition").value
                if {"baseline", "stimulation"} <= set(s.index):
                    isrep = r in reported
                    ax.plot([0, 1], [s["baseline"], s["stimulation"]], marker="o", color=rat_color(r, rats),
                            ls="--" if isrep else "-", mfc="white" if isrep else rat_color(r, rats),
                            label=r + (" (reported)" if isrep else ""))
            x = r_all.loc[m]
            ax.set_title(f"{m.replace('_deg', ' mean').replace('_', ' ')}\nchange {x.mean_change:+.1f} deg, "
                         f"{x.n_same_direction} same sign, p = {x.p_signflip:.3g} (Holm {x.p_holm:.3g})", fontsize=9)
            ax.set_xticks([0, 1], ["baseline", "stimulation"]); ax.set_xlim(-.3, 1.3); ax.set_ylabel("degrees")
        for ax in axes.flat[len(ms):]:
            ax.axis("off")
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f"Rat-level paired change, n = {len(rats)} rats ({FAMILY[fam]})\n"
                     "open markers / dashed = reported values (different pipeline); exact sign-flip test, Holm within family",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(out / f"paired_{fam}.png", dpi=150); plt.close(fig)
    cols = ["rats", "family", "outcome", "n_rats", "mean_baseline", "mean_stimulation", "mean_change",
            "n_same_direction", "p_signflip", "p_holm"]
    print(res[cols].round(3).to_string())


if __name__ == "__main__":
    main()
