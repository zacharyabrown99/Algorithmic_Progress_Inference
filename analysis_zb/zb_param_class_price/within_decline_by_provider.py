"""
Does within-model price decline differ when the builder monopolizes serving
(proprietary -> provider == builder) vs when there's a competitive third-party
hosting market (open weights -> provider often != builder)?

Pricing-power prediction: OPEN models should decline FASTER / be more
front-loaded (competitive hosting commoditizes them), while PROPRIETARY models
hold price longer (builder retains pricing power).

License is the proxy for provider==builder (no explicit provider field exists).
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from price_vs_time_by_param_oom import (
    DATA, NULL_MONTHLY_ENTRIES, RELEASE_DATE_OVERRIDES, parse_release,
)
from within_model_price_decline import build_monthly_blended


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
    df["open"] = (df["lic"] == "Open").astype(int)

    raw, ff, dates = build_monthly_blended(df)
    rows = []
    for idx in df.index:
        rec = raw.loc[idx]
        present = rec[rec.notna() & (rec > 0)]
        if present.empty:
            continue
        m0, last_rec = present.index.min(), present.index.max()
        win = ff.loc[idx]
        win = win[(win.index >= m0) & (win.index <= last_rec)]
        win = win[win.notna() & (win > 0)]
        if win.empty:
            continue
        for d, p in win.items():
            rows.append({"Model": df.loc[idx, "Model"], "open": df.loc[idx, "open"],
                         "lic": df.loc[idx, "lic"], "date": d,
                         "age_yr": months_between(m0, d) / 12.0, "logp": np.log10(p)})
    panel = pd.DataFrame(rows)
    t0 = panel["date"].min()
    panel["t_years"] = (panel["date"] - t0).dt.days / 365.25

    # Genuine movers = models with >=2 DISTINCT prices (not just multi-month-flat).
    distinct = panel.groupby("Model")["logp"].nunique()
    genuine = distinct[distinct >= 2].index
    lic_of = panel.drop_duplicates("Model").set_index("Model")["lic"]
    print("Models per license group:")
    print("  total with monthly data:", panel.groupby("lic")["Model"].nunique().to_dict())
    print("  GENUINE movers (>=2 distinct prices):",
          {lic: int((lic_of.loc[list(genuine)] == lic).sum()) for lic in ["Open", "Proprietary"]})
    print("  -> proprietary within-slope is identified off this tiny set; interpret with care.")

    # Per-group within FE slope + curvature
    for lic in ["Open", "Proprietary"]:
        g = panel[panel["lic"] == lic]
        n_models = g["Model"].nunique()
        if g["Model"].nunique() < 3:
            print(f"\n[{lic}] too few"); continue
        fe = smf.ols("logp ~ t_years + C(Model)", data=g).fit()
        cv = smf.ols("logp ~ age_yr + I(age_yr**2) + C(Model)", data=g).fit()
        s = fe.params["t_years"]; ps = fe.pvalues["t_years"]
        print(f"\n=== {lic} (models={n_models}, obs={int(fe.nobs)}) ===")
        print(f"  within slope (log10$/yr) = {s:+.4f} (p={ps:.2e}) -> x{10**s:.3f}/yr "
              f"({(1-10**s)*100:+.0f}%/yr)")
        a1, a2 = cv.params["age_yr"], cv.params["I(age_yr ** 2)"]
        print(f"  curvature: age={a1:+.4f} (p={cv.pvalues['age_yr']:.2e}), "
              f"age^2={a2:+.4f} (p={cv.pvalues['I(age_yr ** 2)']:.2e})")
        if a2 != 0:
            print(f"    instantaneous launch rate: x{10**a1:.2f}/yr ({(1-10**a1)*100:+.0f}%/yr), "
                  f"min at age {-a1/(2*a2):.2f}yr")

    # Pooled interaction test: does the age-profile differ by openness?
    print("\n=== Interaction test: logp ~ (age + age^2) * open + model FE ===")
    inter = smf.ols("logp ~ age_yr + I(age_yr**2) + age_yr:open + I(age_yr**2):open + C(Model)",
                    data=panel).fit()
    for term in ["age_yr", "I(age_yr ** 2)", "age_yr:open", "I(age_yr ** 2):open"]:
        if term in inter.params:
            b, p = inter.params[term], inter.pvalues[term]
            print(f"  {term:<22} = {b:+.4f}  (p={p:.2e})")
    print("  (age_yr:open < 0 -> open models decline faster; "
          "I(age^2):open captures shape difference)")


if __name__ == "__main__":
    main()
