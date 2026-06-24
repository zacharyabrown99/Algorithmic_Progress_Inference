"""
Graph of within-model price decline: each model's blended price relative to its
own launch (first-listed) price, over the model's age. One line per model with
>=2 recorded monthly observations; colored by license (open = competitive
hosting, proprietary = builder-monopolized). Median trajectory overlaid per
group.

See DATA CAVEAT in within_decline_by_provider.py: most models are single-
observation and excluded here; lines are the minority with a real time series.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from price_vs_time_by_param_oom import (
    DATA, NULL_MONTHLY_ENTRIES, RELEASE_DATE_OVERRIDES, parse_release,
)
from within_model_price_decline import build_monthly_blended

COLORS = {"Open": "#1f77b4", "Proprietary": "#d62728"}


def months_between(a, b):
    return (b.year - a.year) * 12 + (b.month - a.month)


def main():
    df = pd.read_csv(DATA)
    df["release_date"] = df["Release Date"].apply(parse_release)
    for m, d in RELEASE_DATE_OVERRIDES.items():
        df.loc[df["Model"] == m, "release_date"] = parse_release(d)
    for m, cols in NULL_MONTHLY_ENTRIES.items():
        for c in cols:
            if c in df.columns:
                df.loc[df["Model"] == m, c] = np.nan
    df["lic"] = df["License"].astype(str).str.strip()
    raw, ff, dates = build_monthly_blended(df)

    trajtypes = {}  # model -> (lic, ages[], rel[])
    for idx in df.index:
        rec = raw.loc[idx]
        present = rec[rec.notna() & (rec > 0)]
        if present.shape[0] < 2:           # need a real time series
            continue
        lic = df.loc[idx, "lic"]
        if lic not in COLORS:
            continue
        m0, last_rec = present.index.min(), present.index.max()
        win = ff.loc[idx]
        win = win[(win.index >= m0) & (win.index <= last_rec)]
        win = win[win.notna() & (win > 0)]
        p0 = win.iloc[0]
        ages = np.array([months_between(m0, d) for d in win.index])
        rel = win.values / p0
        trajtypes[df.loc[idx, "Model"]] = (lic, ages, rel)

    fig, ax = plt.subplots(figsize=(11, 7))
    for lic in ["Open", "Proprietary"]:
        first = True
        for name, (lc, ages, rel) in trajtypes.items():
            if lc != lic:
                continue
            ax.plot(ages, rel, color=COLORS[lic], alpha=0.28, lw=1.0,
                    label=(f"{lic} models" if first else None))
            first = False

    # median trajectory per license, where >=4 models have coverage
    for lic in ["Open", "Proprietary"]:
        per_age = {}
        for name, (lc, ages, rel) in trajtypes.items():
            if lc != lic:
                continue
            for a, r in zip(ages, rel):
                per_age.setdefault(int(a), []).append(r)
        xs = sorted(a for a, v in per_age.items() if len(v) >= 4)
        meds = [np.median(per_age[a]) for a in xs]
        ax.plot(xs, meds, color=COLORS[lic], lw=3.5,
                label=f"{lic} median (n≥4)")

    ax.axhline(1.0, color="black", lw=1, ls="--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_yticks([0.1, 0.25, 0.5, 1.0, 2.0])
    ax.set_yticklabels(["0.10x", "0.25x", "0.50x", "1.0x (launch)", "2.0x"])
    ax.set_xlabel("Model age (months since first listing)")
    ax.set_ylabel("Blended price relative to launch price")
    n_open = sum(1 for _, (lc, _, _) in trajtypes.items() if lc == "Open")
    n_prop = sum(1 for _, (lc, _, _) in trajtypes.items() if lc == "Proprietary")
    ax.set_title("Within-model price decline relative to launch\n"
                 f"({n_open} open + {n_prop} proprietary models with ≥2 observations; "
                 "open prices fall, proprietary stay flat)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig("within_decline_relative_to_launch.png", dpi=160)
    plt.close(fig)
    print("wrote within_decline_relative_to_launch.png")
    print(f"open lines: {n_open}, proprietary lines: {n_prop}")


if __name__ == "__main__":
    main()
