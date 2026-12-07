"""Ankle and MTP focus figures.

  py make_ankle_mtp_focus.py results\\<run> [--reported reported.csv]

Per trial (0-100 % curves from interval_normalized/trial_curves.csv):
  ankle: mean, peak (push-off), swing minimum, range of motion, % of interval where the peak occurs
  MTP:   mean, minimum (toe bend as the heel lifts), range of motion, % where the minimum occurs
Within-rat: median change (stimulation - baseline) and two-sided Mann-Whitney U on that rat's steps.

Writes <run>/stepwise/: ankle_mtp_curves.png (one row per rat; markers = average peak/minimum),
ankle_mtp_change_table.png (every rat; reported rats where the measure exists),
ankle_mtp_per_step.csv, ankle_mtp_within_rat.csv
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

CC = {"baseline": "#1f5fa8", "stimulation": "#c0392b"}
PCT = np.arange(101)
MEAS = [("ankle_mean", "ankle mean", "deg"), ("ankle_peak", "ankle peak (push-off)", "deg"),
        ("ankle_peak_at", "ankle peak timing", "% of interval"), ("ankle_swing_min", "ankle swing minimum", "deg"),
        ("ankle_rom", "ankle range of motion", "deg"), ("mtp_mean", "MTP mean", "deg"),
        ("mtp_min", "MTP minimum (toe bend)", "deg"), ("mtp_min_at", "MTP minimum timing", "% of interval"),
        ("mtp_rom", "MTP range of motion", "deg")]
REPORTED_MAP = {"ankle_mean": "ankle_deg", "ankle_peak": "ankle_peak", "ankle_swing_min": "ankle_min",
                "ankle_rom": "ankle_rom", "mtp_mean": "mtp_deg", "mtp_min": "mtp_min", "mtp_rom": "mtp_rom"}


def per_step(cur):
    rows = []
    for (rat, cond, ses, tr), g in cur[cur.metric.isin(["ankle_deg", "mtp_deg"])].groupby(["rat", "condition", "session", "trial"]):
        a = g[g.metric == "ankle_deg"].set_index("pct_interval").value.dropna()
        m = g[g.metric == "mtp_deg"].set_index("pct_interval").value.dropna()
        if a.empty or m.empty:
            continue
        rows.append(dict(rat=rat, condition=cond, session=ses, trial=tr,
                         ankle_mean=a.mean(), ankle_peak=a.max(), ankle_peak_at=a.idxmax(),
                         ankle_swing_min=a.loc[a.idxmax():].min(), ankle_rom=a.max() - a.min(),
                         mtp_mean=m.mean(), mtp_min=m.min(), mtp_min_at=m.idxmin(), mtp_rom=m.max() - m.min()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path); ap.add_argument("--reported", type=Path)
    a = ap.parse_args()
    out = a.run / "stepwise"; out.mkdir(exist_ok=True)
    cur = pd.read_csv(a.run / "interval_normalized" / "trial_curves.csv", dtype={"trial": str})
    d = per_step(cur); d.to_csv(out / "ankle_mtp_per_step.csv", index=False)
    rats = sorted(d.rat.unique(), key=str.lower)
    res = []
    for rat in rats:
        g = d[d.rat == rat]; b, s = g[g.condition == "baseline"], g[g.condition == "stimulation"]
        for k, _, _ in MEAS:
            res.append(dict(rat=rat, measure=k, baseline=b[k].median(), stimulation=s[k].median(),
                            change=s[k].median() - b[k].median(), p=mannwhitneyu(b[k], s[k]).pvalue,
                            n_baseline=len(b), n_stimulation=len(s)))
    res = pd.DataFrame(res)
    if a.reported:
        rep = pd.read_csv(a.reported).pivot(index="metric", columns="condition", values="value")
        for k, rk in REPORTED_MAP.items():
            if rk in rep.index:
                res = pd.concat([res, pd.DataFrame([dict(rat="Ekko", measure=k, baseline=rep.at[rk, "baseline"],
                                 stimulation=rep.at[rk, "stimulation"], change=rep.at[rk, "stimulation"] - rep.at[rk, "baseline"],
                                 p=np.nan)])])
    res.to_csv(out / "ankle_mtp_within_rat.csv", index=False)

    # curves: one row per rat
    fig, ax = plt.subplots(len(rats), 2, figsize=(13, 3.3 * len(rats)), squeeze=False)
    for i, rat in enumerate(rats):
        for k, (met, lab, fn) in enumerate((("ankle_deg", "ankle", np.argmax), ("mtp_deg", "MTP", np.argmin))):
            x = ax[i, k]
            for cond, col in CC.items():
                s = cur[(cur.rat == rat) & (cur.metric == met) & (cur.condition == cond)]
                m = s.groupby("pct_interval").value.agg(["mean", "std"]).reindex(PCT)
                n = s.groupby(["session", "trial"]).ngroups
                x.plot(PCT, m["mean"], color=col, lw=2, label=f"{cond} (n = {n})")
                x.fill_between(PCT, m["mean"] - m["std"], m["mean"] + m["std"], color=col, alpha=.13)
                j = int(fn(m["mean"].values)); x.plot(PCT[j], m["mean"].iloc[j], "v" if k == 0 else "^", color=col, ms=9, mec="k")
            r = res[(res.rat == rat)].set_index("measure")
            if k == 0:
                t = (f"{rat} ankle: peak {r.at['ankle_peak', 'change']:+.1f} deg (p = {r.at['ankle_peak', 'p']:.2g}), "
                     f"peak timing {r.at['ankle_peak_at', 'change']:+.0f} % (p = {r.at['ankle_peak_at', 'p']:.2g})")
            else:
                t = (f"{rat} MTP: minimum {r.at['mtp_min', 'change']:+.1f} deg (p = {r.at['mtp_min', 'p']:.2g}), "
                     f"mean {r.at['mtp_mean', 'change']:+.1f} deg (p = {r.at['mtp_mean', 'p']:.2g})")
            x.set_title(t, fontsize=9); x.set_ylabel("degrees"); x.legend(fontsize=7, loc="lower left" if k == 0 else "upper left")
    for x in ax[-1]:
        x.set_xlabel("% of selected interval (foot planted -> lift-off -> landing)")
    fig.suptitle("Ankle (left) and MTP (right) through the step, each rat\n"
                 "triangles = average peak (ankle) / minimum (MTP); band = +-1 SD across steps; "
                 "changes are medians, p = within-rat Mann-Whitney U", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "ankle_mtp_curves.png", dpi=130); plt.close(fig)

    # change table
    allr = rats + (["Ekko"] if a.reported else [])
    tab = res.pivot(index="measure", columns="rat", values="change").reindex([k for k, _, _ in MEAS])[allr]
    pv = res.pivot(index="measure", columns="rat", values="p").reindex(tab.index)[allr]
    fig, x = plt.subplots(figsize=(1.6 * len(allr) + 5, 0.62 * len(tab) + 2))
    v = tab.values.astype(float); deg = np.array([u == "deg" for _, _, u in MEAS])
    lim = np.nanmax(np.abs(v[deg])); show = np.where(deg[:, None], v, np.nan)
    x.imshow(show, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(v.shape[0]):
        for k in range(v.shape[1]):
            if np.isfinite(v[i, k]):
                star = "" if not np.isfinite(pv.values[i, k]) else ("*" if pv.values[i, k] < .05 else "")
                unit = "%" if not deg[i] else ""
                x.text(k, i, f"{v[i, k]:+.1f}{unit}{star}", ha="center", va="center", fontsize=9,
                       fontweight="bold" if star else "normal", color="white" if deg[i] and abs(v[i, k]) > .6 * lim else "black")
            else:
                x.text(k, i, "n/a", ha="center", va="center", fontsize=8, color="grey")
    x.set_xticks(range(len(allr)), [r + (" (reported)" if r == "Ekko" else "") for r in allr])
    x.set_yticks(range(len(tab)), [f"{lab} ({u})" for _, lab, u in MEAS])
    x.set_title("Ankle and MTP: stimulation - baseline for every rat (median of steps)\n"
                "red = angle opens / goes up, blue = closes; timing rows (%) uncoloured; "
                "* bold = within-rat p < 0.05", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "ankle_mtp_change_table.png", dpi=140); plt.close(fig)
    print(tab.round(1).to_string())


if __name__ == "__main__":
    main()
