"""Step-by-step figures: one page per tracked rat, then all rats together.

  py make_stepwise.py results\\<run> [--reported reported.csv]

Needs the run's interval_normalized/trial_curves.csv (interval_normalized.py) and each
interval's frame_measurements.csv (gait_analysis.py); with --reported, rats that exist only as
reported summary values (e.g. Ekko) are added to the all-rats paired panels (open markers).

Per rat (stepwise/rat_<rat>.png):
  row 1  knee / ankle / MTP angle, 0-100 % of the selected interval: mean +-1 SD across trials
  row 2  per-trial mean angle, baseline vs stimulation (each dot = one step/interval)
  row 3  per-trial ankle peak, knee minimum, and toe speed over the interval
  Within-rat p values: two-sided Mann-Whitney U on that rat's steps. They describe this one
  rat (as in Ekko's slides) and are NOT evidence across rats.
All rats (stepwise/all_rats.png, stepwise/all_rats_change_table.png):
  generalised curves (mean of rat means, +-1 SD across rats), rat-level paired changes, and a
  table of every rat's change with an exact sign-flip test across rats.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gait_stats import sign_flip
from gait_common import rat_color

CC = {"baseline": "#1f5fa8", "stimulation": "#c0392b"}
J = ["knee", "ankle", "mtp"]
PCT = np.arange(101)


def trial_values(run):
    pi = pd.read_csv(run / "processed_intervals.csv", dtype=str, keep_default_na=False)
    rows = []
    for r in pi.itertuples():
        fm = pd.read_csv(run / r.folder / "frame_measurements.csv")
        rec = dict(rat=r.rat, condition=r.condition, session=r.session, trial=r.trial)
        for j in J:
            a = fm[f"{j}_deg"].dropna()
            rec[f"{j}_mean"], rec[f"{j}_peak"], rec[f"{j}_min"] = a.mean(), a.max(), a.min()
        rows.append(rec)
    return pd.DataFrame(rows).groupby(["rat", "condition", "session", "trial"], as_index=False).mean(numeric_only=True)


def mw(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan


def ptxt(p):
    return "p < 0.001" if p < .001 else f"p = {p:.3f}"


def curve(ax, cur, metric, title, ylabel):
    for cond, col in CC.items():
        s = cur[(cur.metric == metric) & (cur.condition == cond)]
        if s.empty:
            continue
        g = s.groupby("pct_interval").value.agg(["mean", "std"]).reindex(PCT)
        n = s.groupby(["session", "trial"]).ngroups
        ax.plot(PCT, g["mean"], color=col, lw=2, label=f"{cond} (n = {n})")
        ax.fill_between(PCT, g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=.15)
    ax.set_title(title, fontsize=10); ax.set_ylabel(ylabel); ax.set_xlabel("% of selected interval"); ax.legend(fontsize=7)


def strip(ax, tv, col, title):
    data = [tv.loc[tv.condition == c, col].dropna().values for c in CC]
    for i, (c, d) in enumerate(zip(CC, data)):
        x = i + (np.random.default_rng(0).random(len(d)) - .5) * .25
        ax.scatter(x, d, s=14, color=CC[c], alpha=.6)
        if len(d):
            ax.plot([i - .25, i + .25], [np.median(d)] * 2, color="k", lw=2)
    p = mw(*data); dm = np.median(data[1]) - np.median(data[0]) if all(len(d) for d in data) else np.nan
    ax.set_xticks([0, 1], list(CC)); ax.set_xlim(-.6, 1.6); ax.set_ylabel("degrees")
    ax.set_title(f"{title}\nmedian change {dm:+.1f} deg, within-rat {ptxt(p)}", fontsize=9)
    return dm, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path); ap.add_argument("--reported", type=Path)
    a = ap.parse_args()
    out = a.run / "stepwise"; out.mkdir(exist_ok=True)
    cur = pd.read_csv(a.run / "interval_normalized" / "trial_curves.csv", dtype={"trial": str})
    tv = trial_values(a.run); tv.to_csv(out / "per_step_values.csv", index=False)
    rats = sorted(tv.rat.unique(), key=str.lower)
    summary = []
    for rat in rats:
        c, t = cur[cur.rat == rat], tv[tv.rat == rat]
        fig, ax = plt.subplots(3, 3, figsize=(14, 12))
        for k, j in enumerate(J):
            curve(ax[0, k], c, f"{j}_deg", f"{j} angle over the step", "degrees")
        for k, j in enumerate(J):
            dm, p = strip(ax[1, k], t, f"{j}_mean", f"{j} mean angle (one dot = one step)")
            summary.append(dict(rat=rat, measure=f"{j}_mean", median_change=dm, within_rat_p=p))
        for k, (col, ttl) in enumerate((("ankle_peak", "ankle peak (push-off)"), ("knee_min", "knee minimum (most flexed)"))):
            dm, p = strip(ax[2, k], t, col, ttl); summary.append(dict(rat=rat, measure=col, median_change=dm, within_rat_p=p))
        curve(ax[2, 2], c, "TOE_px_frame", "toe speed over the step", "px/frame")
        nb, ns = (t.condition == "baseline").sum(), (t.condition == "stimulation").sum()
        fig.suptitle(f"{rat}: baseline ({nb} steps) vs stimulation ({ns} steps)\n"
                     "row 1: average step (band = +-1 SD across steps)   row 2-3: one dot per step, bar = median; "
                     "within-rat Mann-Whitney U (describes this rat only)", fontsize=11)
        fig.tight_layout(); fig.savefig(out / f"rat_{rat}.png", dpi=130); plt.close(fig)
    pd.DataFrame(summary).to_csv(out / "within_rat_summary.csv", index=False)

    # ---- all rats together
    rv = tv.groupby(["rat", "condition", "session"]).mean(numeric_only=True).groupby(["rat", "condition"]).mean()
    rv = rv.reset_index().melt(["rat", "condition"], var_name="metric")
    reported = []
    if a.reported:
        rep = pd.read_csv(a.reported)
        rep["metric"] = rep.metric.str.replace("_deg", "_mean", regex=False)
        reported = sorted(rep.rat.unique()); rv = pd.concat([rv, rep[["rat", "condition", "metric", "value"]]])
    allr = sorted(rv.rat.unique(), key=str.lower)
    colr = {r: rat_color(r, allr) for r in allr}
    ratcur = cur.groupby(["rat", "condition", "session", "metric", "pct_interval"]).value.mean() \
                .groupby(["rat", "condition", "metric", "pct_interval"]).mean().reset_index()
    fig, ax = plt.subplots(3, 3, figsize=(14, 12))
    for k, j in enumerate(J):
        x = ax[0, k]
        for cond, col in CC.items():
            s = ratcur[(ratcur.metric == f"{j}_deg") & (ratcur.condition == cond)]
            for _, g in s.groupby("rat"):
                x.plot(g.pct_interval, g.value, color=col, alpha=.25, lw=.8)
            m = s.groupby("pct_interval").value.agg(["mean", "std"]).reindex(PCT)
            x.plot(PCT, m["mean"], color=col, lw=2.2, label=f"{cond} (n = {s.rat.nunique()} rats)")
            x.fill_between(PCT, m["mean"] - m["std"], m["mean"] + m["std"], color=col, alpha=.12)
        x.set_title(f"{j} angle: all tracked rats", fontsize=10); x.set_xlabel("% of selected interval"); x.set_ylabel("degrees"); x.legend(fontsize=7)
    table = []
    panels = [f"{j}_mean" for j in J] + ["ankle_peak", "knee_min", "mtp_min"]
    for x, m in zip(ax[1:].flat, panels):
        w = rv[rv.metric == m].pivot(index="rat", columns="condition", values="value").dropna()
        for r, row in w.iterrows():
            rep_ = r in reported
            x.plot([0, 1], [row.baseline, row.stimulation], marker="o", color=colr[r], ls="--" if rep_ else "-",
                   mfc="white" if rep_ else colr[r], label=r + (" (reported)" if rep_ else ""))
        chg = w.stimulation - w.baseline; p, _ = sign_flip(chg.values)
        same = int(max((chg > 0).sum(), (chg < 0).sum()))
        x.set_title(f"{m.replace('_', ' ')}: mean change {chg.mean():+.1f} deg\n{same}/{len(chg)} rats same direction, "
                    f"sign-flip p = {p:.3g} (min possible {2 / 2 ** len(chg):.3g})", fontsize=9)
        x.set_xticks([0, 1], list(CC)); x.set_xlim(-.3, 1.3); x.set_ylabel("degrees")
        table.append(dict(measure=m, **{r: chg.get(r, np.nan) for r in allr}, mean=chg.mean(),
                          same_direction=f"{same}/{len(chg)}", p=p))
    ax[1, 0].legend(fontsize=7)
    fig.suptitle("All rats together\nrow 1: average step of the tracked rats (thin = each rat, band = +-1 SD across rats)   "
                 "rows 2-3: one line per rat (open/dashed = reported values from a different pipeline)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "all_rats.png", dpi=130); plt.close(fig)

    tb = pd.DataFrame(table); tb.to_csv(out / "all_rats_change_table.csv", index=False)
    vals = tb[allr].values.astype(float); lim = np.nanmax(np.abs(vals))
    fig, x = plt.subplots(figsize=(1.4 * len(allr) + 4, 0.6 * len(tb) + 2))
    im = x.imshow(vals, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(vals.shape[0]):
        for k in range(vals.shape[1]):
            if np.isfinite(vals[i, k]):
                x.text(k, i, f"{vals[i, k]:+.1f}", ha="center", va="center", fontsize=9, color="white" if abs(vals[i, k]) > .6 * lim else "black")
    x.set_xticks(range(len(allr)), [r + (" *" if r in reported else "") for r in allr])
    x.set_yticks(range(len(tb)), [f"{m.replace('_', ' ')}   ({s}, p = {p:.2g})" for m, s, p in zip(tb.measure, tb.same_direction, tb.p)])
    plt.colorbar(im, ax=x, label="stimulation - baseline (deg)")
    x.set_title("Change with stimulation, every rat (red = angle goes up, blue = goes down)\n* reported values (different pipeline)", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "all_rats_change_table.png", dpi=140); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
