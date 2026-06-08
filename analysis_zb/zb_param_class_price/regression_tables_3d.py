"""
Regression tables for the 3D-plot model, active params, repo-style Pareto frontier.

Model A (matches the 3D surface):
    log10(price) = b0 + b1 * time_years + b2 * log10(active_params)

Model B (adds interaction):
    log10(price) = b0 + b1 * time_years + b2 * log10(active_params)
                   + b3 * time_years * log10(active_params)
  Reported both uncentered and mean-centered (centering makes the b1/b2 main
  effects interpretable as average marginal effects rather than effects at
  time=0 / params=1B).

Replicates main()'s preprocessing exactly so numbers match the committed plots.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from price_vs_time_by_param_oom import (
    ACTIVE_PARAM_OVERRIDES, BENCH_COLS, DATA, DROP_MODELS_ACTIVE_ONLY,
    DROP_MODELS_ALWAYS, NULL_MONTHLY_ENTRIES, RELEASE_DATE_OVERRIDES,
    build_panel, parse_release, parse_score,
)


def load_active_pareto_panel():
    df = pd.read_csv(DATA)
    df["release_date"] = df["Release Date"].apply(parse_release)
    for b in BENCH_COLS:
        df[b] = df[b].apply(parse_score)

    # Same corrections as main()
    for model_name, new_date in RELEASE_DATE_OVERRIDES.items():
        mask = df["Model"] == model_name
        df.loc[mask, "Release Date"] = new_date
        df.loc[mask, "release_date"] = parse_release(new_date)
    for model_name, cols in NULL_MONTHLY_ENTRIES.items():
        mask = df["Model"] == model_name
        for c in cols:
            if c in df.columns:
                df.loc[mask, c] = np.nan
    for model_name, val in ACTIVE_PARAM_OVERRIDES.items():
        df.loc[df["Model"] == model_name, "Known Active Parameters"] = val
    df = df[~df["Model"].isin(DROP_MODELS_ALWAYS)].reset_index(drop=True)
    # active variant -> also drop active-only
    df = df[~df["Model"].isin(DROP_MODELS_ACTIVE_ONLY)].reset_index(drop=True)

    panel, _, _ = build_panel(df, "active", "pareto_price_score")
    d = panel.copy()
    d = d[d["blended_price"] > 0]
    d["log_price"] = np.log10(d["blended_price"])
    d["log_params"] = np.log10(d["param_for_oom"])
    d = d.dropna(subset=["log_price", "t_years", "log_params"])
    return d.reset_index(drop=True)


def tidy(res, names=None):
    out = []
    ci = res.conf_int(alpha=0.05)
    for term in res.params.index:
        out.append({
            "term": term,
            "coef": res.params[term],
            "std_err": res.bse[term],
            "t": res.tvalues[term],
            "p_value": res.pvalues[term],
            "ci_lo": ci.loc[term, 0],
            "ci_hi": ci.loc[term, 1],
        })
    return pd.DataFrame(out)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "." if p < 0.10 else ""


def show(title, res):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    t = tidy(res)
    print(f"{'term':<28}{'coef':>10}{'std_err':>10}{'t':>8}{'p':>10}   95% CI")
    for _, r in t.iterrows():
        print(f"{r['term']:<28}{r['coef']:>10.4f}{r['std_err']:>10.4f}"
              f"{r['t']:>8.2f}{r['p_value']:>10.2e} {stars(r['p_value']):<3}"
              f" [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]")
    print(f"\n  n={int(res.nobs)}  R2={res.rsquared:.4f}  adjR2={res.rsquared_adj:.4f}")
    print(f"  Overall F({int(res.df_model)},{int(res.df_resid)})={res.fvalue:.3f}  "
          f"Prob(F)={res.f_pvalue:.3e}")


def main():
    d = load_active_pareto_panel()
    print(f"Panel: n={len(d)} models (active params, repo-style Pareto frontier)")
    print(f"  time range: {d['t_years'].min():.2f}-{d['t_years'].max():.2f} yrs "
          f"since {d['t0'].iloc[0].date()}")
    print(f"  corr(time, log10 params) = {d['t_years'].corr(d['log_params']):+.3f}")

    # Model A: no interaction (the 3D plot)
    mA = smf.ols("log_price ~ t_years + log_params", data=d).fit()
    show("MODEL A:  log10(price) ~ time + log10(active params)   [the 3D plot]", mA)

    # Model B uncentered
    mB = smf.ols("log_price ~ t_years * log_params", data=d).fit()
    show("MODEL B:  + time x log10(params) interaction  (UNCENTERED)", mB)

    # Model B centered
    d2 = d.copy()
    d2["t_c"] = d2["t_years"] - d2["t_years"].mean()
    d2["lp_c"] = d2["log_params"] - d2["log_params"].mean()
    mBc = smf.ols("log_price ~ t_c * lp_c", data=d2).fit()
    show("MODEL B (centered): main effects = avg marginal effects", mBc)

    # Nested F-test: does the interaction improve fit?
    print("\n" + "-" * 78)
    ftest = mB.compare_f_test(mA)
    print(f"Nested F-test (Model B vs Model A): F={ftest[0]:.3f}, p={ftest[1]:.4f}, "
          f"df_diff={int(ftest[2])}")
    print(f"  R2: {mA.rsquared:.4f} -> {mB.rsquared:.4f}   "
          f"adjR2: {mA.rsquared_adj:.4f} -> {mB.rsquared_adj:.4f}")

    # VIF-ish collinearity note for the interaction model
    print("\nVIF (uncentered interaction model):")
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    X = sm.add_constant(pd.DataFrame({
        "t_years": d["t_years"], "log_params": d["log_params"],
        "t_x_lp": d["t_years"] * d["log_params"],
    }))
    for i, c in enumerate(X.columns):
        print(f"  {c:<12} VIF={variance_inflation_factor(X.values, i):.2f}")
    Xc = sm.add_constant(pd.DataFrame({
        "t_c": d2["t_c"], "lp_c": d2["lp_c"], "t_x_lp": d2["t_c"] * d2["lp_c"],
    }))
    print("VIF (centered interaction model):")
    for i, c in enumerate(Xc.columns):
        print(f"  {c:<12} VIF={variance_inflation_factor(Xc.values, i):.2f}")


if __name__ == "__main__":
    main()
