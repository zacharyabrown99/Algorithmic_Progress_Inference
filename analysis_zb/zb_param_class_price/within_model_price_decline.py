"""
WITHIN-MODEL price decline (side analysis).

How much does a *given model's own* blended price fall over time, using the
monthly price columns (the only time-varying price source; the static AA
"Standard" price is a single number per model and carries no within-model
signal).

Two parts:
  1. Full-history within estimate:
     - Pooled within (fixed-effects) regression: log10(price) ~ t_years + model FE.
       The slope is the average within-model price trend, net of any cross-model
       level differences.
     - Distribution of per-model annualized declines (models with >=3 monthly obs).
  2. Decline over the first n months (n = 1, 3, 6):
     - For each model anchored at its first observed price month m0, compare the
       forward-filled price at m0 vs m0+n. A model is included at horizon n only
       if its price is tracked through at least m0+n (otherwise the later price
       is unknown, not "unchanged").

Data corrections (same as the main analysis):
  - Llama 3.1 8B release date -> 2024-07-23
  - Qwen3 235B A22B (Reasoning) bogus 7/1/2024 monthly entries nulled

DATA CAVEAT (do not lose this): the within-model signal is sparse. Most models
have only ONE recorded monthly price observation, so they carry no within-model
information and are absorbed by their fixed effect -- the ~-30%/yr within slope
is identified entirely off the minority observed at >=2 time points (and is
even sparser for proprietary models; see within_decline_by_provider.py, where
78/99 proprietary models are single-observation). "Flat" for a single-obs model
is assumed, not observed; whether that assumption holds depends on AA logging a
new monthly entry only on a price change.
"""

import re

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from price_vs_time_by_param_oom import (
    DATA, NULL_MONTHLY_ENTRIES, RELEASE_DATE_OVERRIDES, parse_release,
)


def to_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace("$", "", regex=False).str.strip(), errors="coerce"
    )


def month_index(ts):
    return ts.year * 12 + (ts.month - 1)


def build_monthly_blended(df):
    """Return wide DataFrame: index=model row, columns=month Timestamp,
    values=blended price, forward-filled per model. Plus the raw (un-ffilled)
    blended matrix to identify first/last *recorded* months."""
    pat = re.compile(r"(\d+)/(\d+)/(\d+)\s+(input|output)\s+price", re.IGNORECASE)
    pairs = {}
    for c in df.columns:
        m = pat.search(c)
        if not m:
            continue
        mo, _, yr, kind = m.groups()
        yr_full = int(yr) if int(yr) > 1000 else 2000 + int(yr)
        pairs.setdefault((yr_full, int(mo)), {})[kind.lower()] = c
    months = sorted(pairs.keys())
    dates = [pd.Timestamp(year=y, month=m, day=1) for (y, m) in months]

    inp = pd.DataFrame(index=df.index)
    out = pd.DataFrame(index=df.index)
    for (y, m), d in zip(months, dates):
        cols = pairs[(y, m)]
        inp[d] = to_num(df[cols["input"]]) if "input" in cols else np.nan
        out[d] = to_num(df[cols["output"]]) if "output" in cols else np.nan
    blended_raw = (3 * inp + out) / 4
    blended_ff = ((3 * inp.ffill(axis=1) + out.ffill(axis=1)) / 4)
    return blended_raw, blended_ff, dates


def main():
    df = pd.read_csv(DATA)
    df["release_date"] = df["Release Date"].apply(parse_release)
    for model_name, new_date in RELEASE_DATE_OVERRIDES.items():
        df.loc[df["Model"] == model_name, "release_date"] = parse_release(new_date)
    for model_name, cols in NULL_MONTHLY_ENTRIES.items():
        mask = df["Model"] == model_name
        for c in cols:
            if c in df.columns:
                df.loc[mask, c] = np.nan

    blended_raw, blended_ff, dates = build_monthly_blended(df)

    # Per-model trajectory restricted to [first recorded, last recorded] window,
    # forward-filled in between. Build a long panel.
    rows = []
    per_model = {}
    for idx in df.index:
        rec = blended_raw.loc[idx]
        present = rec[rec.notna() & (rec > 0)]
        if present.empty:
            continue
        first_d, last_d = present.index.min(), present.index.max()
        traj = blended_ff.loc[idx]
        window = traj[(traj.index >= first_d) & (traj.index <= last_d)]
        window = window[window.notna() & (window > 0)]
        if window.empty:
            continue
        model = df.loc[idx, "Model"]
        per_model[model] = {
            "first_d": first_d, "last_d": last_d,
            "n_recorded": int(present.shape[0]),
            "n_distinct": int(present.round(6).nunique()),
            "traj_ff": traj,  # full ffilled row (for n-month lookups)
        }
        for d, p in window.items():
            rows.append({"Model": model, "date": d, "price": p})
    panel = pd.DataFrame(rows)
    t0 = panel["date"].min()
    panel["t_years"] = (panel["date"] - t0).dt.days / 365.25

    n_models = panel["Model"].nunique()
    n_multi = sum(1 for v in per_model.values() if v["n_distinct"] >= 2)
    print(f"Models with any monthly price: {n_models}")
    print(f"Models whose price actually changed (>=2 distinct values): {n_multi}")
    print(f"Panel rows (model-months within each model's recorded window): {len(panel)}")

    # ---- Part 1a: pooled within (fixed-effects) regression ----
    fe = smf.ols("np.log10(price) ~ t_years + C(Model)", data=panel).fit()
    slope = fe.params["t_years"]
    p = fe.pvalues["t_years"]
    ci = fe.conf_int().loc["t_years"]
    print("\n=== WITHIN (model fixed-effects) regression: log10(price) ~ time + model FE ===")
    print(f"  within slope = {slope:+.4f} log10($)/yr  (p={p:.3e}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}])")
    print(f"  annual within factor = x{10**slope:.3f}/yr  "
          f"(i.e. {(1-10**slope)*100:+.1f}% per year)")
    print(f"  n_obs={int(fe.nobs)}, models(FE)={n_models}")

    # ---- Part 1b: per-model annualized slopes (>=3 monthly obs, >=2 distinct) ----
    slopes = []
    for model, g in panel.groupby("Model"):
        info = per_model[model]
        if len(g) < 3 or info["n_distinct"] < 2:
            continue
        x = g["t_years"].to_numpy()
        y = np.log10(g["price"].to_numpy())
        if np.ptp(x) == 0:
            continue
        b = np.polyfit(x, y, 1)[0]
        slopes.append(b)
    slopes = np.array(slopes)
    print(f"\n=== Per-model annualized log10 slopes (n={len(slopes)} models w/ >=3 obs & price change) ===")
    print(f"  median = {np.median(slopes):+.4f} log10($)/yr (x{10**np.median(slopes):.3f}/yr)")
    print(f"  mean   = {slopes.mean():+.4f} log10($)/yr (x{10**slopes.mean():.3f}/yr)")
    print(f"  fraction declining (slope<0): {(slopes<0).mean()*100:.0f}%")

    # ---- Part 2: decline over first n months ----
    print("\n=== Decline over first n months (anchored at first recorded price month) ===")
    for n in (1, 3, 6):
        factors = []  # p0 / p_n  (>1 = cheaper)
        pct = []
        declined = 0
        n_inc = 0
        for model, info in per_model.items():
            m0 = info["first_d"]
            target = m0 + pd.DateOffset(months=n)
            # require coverage: last recorded month at/after target
            if info["last_d"] < target:
                continue
            traj = info["traj_ff"]
            # nearest available month columns
            if m0 not in traj.index:
                continue
            # find the column equal to target month (day=1)
            tgt = pd.Timestamp(year=target.year, month=target.month, day=1)
            if tgt not in traj.index:
                continue
            p0, pn = traj[m0], traj[tgt]
            if pd.isna(p0) or pd.isna(pn) or p0 <= 0 or pn <= 0:
                continue
            factors.append(p0 / pn)
            pct.append((p0 - pn) / p0 * 100)
            declined += int(pn < p0 - 1e-12)
            n_inc += 1
        factors = np.array(factors)
        pct = np.array(pct)
        print(f"\n  n={n} months: models with coverage = {n_inc}")
        print(f"    median price change = {np.median(pct):+.1f}%  "
              f"(median factor x{np.median(factors):.3f} cheaper)")
        print(f"    mean   price change = {pct.mean():+.1f}%  "
              f"(mean factor x{factors.mean():.3f})")
        print(f"    fraction that fell  = {declined/n_inc*100:.0f}%  "
              f"({declined}/{n_inc})")


if __name__ == "__main__":
    main()
