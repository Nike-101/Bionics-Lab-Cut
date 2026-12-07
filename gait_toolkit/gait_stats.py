"""Group inference on rat-level paired changes (stimulation - baseline).

  py gait_stats.py <results_folder> [--outcomes knee_deg ankle_deg mtp_deg]

Outcomes must be chosen BEFORE looking at results; the defaults are the three joint-angle
means. Pixel speeds are excluded by default because camera scale can differ between rats;
add e.g. TOE_mm_s only when every rat has a mm_per_px calibration.

Replicate = rat. Each rat's value per condition is gait_analysis.py's rat_condition_means
(frames pooled within trial -> trials averaged within session -> sessions averaged). Only rats
with both conditions are paired.

Test: exact two-sided sign-flip (paired permutation) test of the mean paired difference.
All 2^n sign assignments of the n non-zero differences are enumerated; p = share of
assignments whose |mean| >= the observed |mean|. Assumption: under H0 each rat's difference
is symmetric about 0 (exchangeable signs); rats independent. With n pairs the smallest
possible p is 2/2^n: n=5 -> 0.0625, so p < 0.05 is impossible with five rats. Multiple
outcomes: Holm step-down adjustment across the listed outcomes.
Effect sizes: mean change, SD of changes, dz = mean/SD, and each rat's change.
"""
import argparse, itertools
from pathlib import Path
import numpy as np, pandas as pd


def sign_flip(d):
    d = np.asarray(d, float); d = d[d != 0]; n = len(d)
    if n == 0:
        return np.nan, 0
    obs = abs(d.mean())
    means = [abs((d * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=n)]
    return float(np.mean(np.array(means) >= obs - 1e-12)), n


def holm(p):
    p = np.asarray(p, float); m = np.isfinite(p).sum(); order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    adj = np.full_like(p, np.nan); running = 0
    for rank, i in enumerate(order):
        if not np.isfinite(p[i]):
            continue
        running = max(running, min(1, (m - rank) * p[i])); adj[i] = running
    return adj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results"); ap.add_argument("--outcomes", nargs="+", default=["knee_deg", "ankle_deg", "mtp_deg"])
    a = ap.parse_args(); R = Path(a.results)
    rat = pd.read_csv(R / "rat_condition_means.csv")
    trials = pd.read_csv(R / "trial_means.csv")
    rows = []
    for o in a.outcomes:
        w = rat[rat.metric == o].pivot(index="rat", columns="condition", values="value")
        w = w.reindex(columns=["baseline", "stimulation"]).dropna()
        d = (w.stimulation - w.baseline)
        p, n_nz = sign_flip(d.values)
        nt = trials[(trials.metric == o) & trials.value.notna()].groupby("condition").size().to_dict()
        rows.append(dict(outcome=o, n_rats_paired=len(w), n_nonzero=n_nz,
                         n_trials_baseline=nt.get("baseline", 0), n_trials_stimulation=nt.get("stimulation", 0),
                         mean_baseline=w.baseline.mean(), mean_stimulation=w.stimulation.mean(),
                         mean_change=d.mean(), sd_change=d.std(), dz=d.mean() / d.std() if len(d) > 1 and d.std() > 0 else np.nan,
                         min_possible_p=2 / 2 ** n_nz if n_nz else np.nan, p_signflip=p,
                         per_rat_change="; ".join(f"{r}: {v:+.3g}" for r, v in d.items())))
    out = pd.DataFrame(rows); out["p_holm"] = holm(out.p_signflip)
    out["note"] = np.where(out.n_rats_paired < 2, "fewer than 2 paired rats: descriptive only, no test",
                  np.where(out.min_possible_p > 0.05, "too few rats for p<0.05 to be possible: report effect sizes", ""))
    out.loc[out.n_rats_paired < 2, ["p_signflip", "p_holm"]] = np.nan
    out.to_csv(R / "statistical_results.csv", index=False)
    print(out.drop(columns="per_rat_change").to_string(index=False))
    print("\nper-rat changes:"); [print(" ", r.outcome, r.per_rat_change) for r in out.itertuples()]
    print("wrote", R / "statistical_results.csv")
