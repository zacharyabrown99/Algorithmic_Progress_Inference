"""
Price/M tokens at release-date, stratified by parameter-count OOM.

Two variants:
  * total params (uses `Parameters` column)
  * active params (uses `Known Active Parameters`; falls back to `Parameters`
    for models with no active-param value, treating them as dense)

Filtering: keep only models that are "top" on at least one benchmark within
their parameter OOM class - i.e. on the Pareto frontier of (release_date, score)
within that class for at least one benchmark. The frontier filter is recomputed
per variant since the OOM strata change.

For each variant, outputs:
  1. price vs time, scatter + per-stratum linear regression
  2. log10(price) vs time, scatter + per-stratum linear regression
  3. price vs raw parameter count (no stratification), with coef and R^2
  4. 3D plot: log10(price) ~ time + log10(params), with regression surface
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "new_econ_eval.csv"
OUT = Path(__file__).resolve().parent

BENCH_COLS = [
    "MMLU-Pro (Reasoning & Knowledge)",
    "GPQA Diamond (Scientific Reasoning)",
    "Humanity's Last Exam (Reasoning & Knowledge)",
    "LiveCodeBench (Coding)",
    "SciCode (Coding)",
    "HumanEval (Coding)",
    "MATH-500 (Quantitative Reasoning)",
    "AIME 2024 (Competition Math)",
]

# --- Manual data corrections ---
# DeepSeek Coder V2 Lite is MoE (16B total / 2.4B active per the published spec)
# but the dataset leaves `Known Active Parameters` blank for it.
ACTIVE_PARAM_OVERRIDES = {
    "DeepSeek Coder V2 Lite": 2.4,
}
# CSV release-date errors: maps Model -> correct release date string.
RELEASE_DATE_OVERRIDES = {
    # Meta released Llama 3.1 8B on 2024-07-23, not 2025-02-01.
    "Llama 3.1 8B": "7/23/2024",
}
# Bogus monthly price entries: maps Model -> list of (column, reason).
# Qwen3 235B A22B and (Reasoning) have 7/1/2024 entries with the same numbers
# as their 7/1/2025 entries — a 1-year date-shift duplication, not real data.
NULL_MONTHLY_ENTRIES = {
    "Qwen3 235B A22B": ["7/1/2024 input price", "7/1/2024 output price"],
    "Qwen3 235B A22B (Reasoning)": ["7/1/2024 input price", "7/1/2024 output price"],
}
# Architectures we exclude entirely (non-standard / unclassifiable).
DROP_MODELS_ALWAYS = {"Codestral-Mamba"}
# Excluded only from the active-params variants (architecture uncertain enough
# that the active-param classification can't be trusted, but total params is
# still a meaningful number).
DROP_MODELS_ACTIVE_ONLY = {"Reka Core"}


def parse_score(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().replace("%", "")
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return v / 100.0 if v > 1 else v


def parse_release(x):
    if pd.isna(x):
        return pd.NaT
    return pd.to_datetime(x, errors="coerce")


def _to_num(series):
    return pd.to_numeric(
        series.astype(str).str.replace("$", "", regex=False).str.strip(),
        errors="coerce",
    )


def get_release_date_price(df, model_col="Model"):
    """For each model, return one (release_date, blended_price) pair using the
    AA Standard blended price, with fallback to the monthly time-series."""
    pat = re.compile(r"(\d+)/(\d+)/(\d+)\s+(input|output)\s+price", re.IGNORECASE)
    pairs = {}
    for c in df.columns:
        m = pat.search(c)
        if not m:
            continue
        mo, _, yr, kind = m.groups()
        yr_full = int(yr) if int(yr) > 1000 else 2000 + int(yr)
        pairs.setdefault((yr_full, int(mo)), {})[kind.lower()] = c

    months_sorted = sorted(pairs.keys())
    month_dates = [pd.Timestamp(year=y, month=m, day=1) for (y, m) in months_sorted]

    input_wide = pd.DataFrame(index=df.index)
    output_wide = pd.DataFrame(index=df.index)
    for (y, m), date in zip(months_sorted, month_dates):
        cols = pairs[(y, m)]
        input_wide[date] = _to_num(df[cols["input"]]) if "input" in cols else np.nan
        output_wide[date] = _to_num(df[cols["output"]]) if "output" in cols else np.nan
    input_ffill = input_wide.ffill(axis=1)
    output_ffill = output_wide.ffill(axis=1)
    earliest_input = input_wide.bfill(axis=1).iloc[:, 0]
    earliest_output = output_wide.bfill(axis=1).iloc[:, 0]
    earliest_month = month_dates[0] if month_dates else None

    static_col = "Blended Price Standard\n USD/1M Tokens"
    static_blended = _to_num(df[static_col]) if static_col in df.columns else pd.Series(np.nan, index=df.index)

    out_rows = []
    for idx, row in df.iterrows():
        rd = row["release_date"]
        if pd.isna(rd):
            continue
        bp = static_blended.loc[idx] if idx in static_blended.index else np.nan
        source = "aa_standard_blended"
        if pd.isna(bp) and earliest_month is not None:
            rd_month = pd.Timestamp(year=rd.year, month=rd.month, day=1)
            if rd_month < earliest_month:
                ip, op = earliest_input.loc[idx], earliest_output.loc[idx]
                source = "earliest_monthly_pre_release"
            elif rd_month in input_ffill.columns:
                ip, op = input_ffill.loc[idx, rd_month], output_ffill.loc[idx, rd_month]
                source = "monthly_at_release"
            else:
                ip, op = input_ffill.iloc[idx, -1], output_ffill.iloc[idx, -1]
                source = "monthly_last_available"
            if pd.notna(ip) and pd.notna(op):
                bp = (3 * ip + op) / 4
        if pd.isna(bp):
            continue
        out_rows.append({
            "Model": row[model_col],
            "release_date": rd,
            "blended_price": float(bp),
            "price_source": source,
        })
    return pd.DataFrame(out_rows)


def assign_oom_label(p):
    if pd.isna(p) or p < 1 or p >= 1000:
        return None
    e = int(np.floor(np.log10(p)))
    if e == 0:
        return "1-10B"
    if e == 1:
        return "10-100B"
    if e == 2:
        return "100-1000B"
    return None


def is_frontier_in_class(models_df):
    """Top-score frontier: a model is kept if, on at least one benchmark within
    its OOM class, no earlier-released model has a strictly higher score."""
    keep = set()
    for _, g in models_df.groupby("oom"):
        for b in BENCH_COLS:
            sub = g[["Model", "release_date", b]].dropna()
            if sub.empty:
                continue
            sub = sub.sort_values("release_date")
            best = -np.inf
            for _, row in sub.iterrows():
                if row[b] >= best:
                    keep.add(row["Model"])
                    best = max(best, row[b])
    return keep


def is_price_score_pareto_in_class(models_df, price_map):
    """Price-vs-score Pareto frontier (matches the original repo's method):
    for each benchmark and each release date T within an OOM class, compute the
    Pareto frontier of (price, score) over all models released by T. A model is
    kept if it is on the frontier for at least one benchmark at at least one
    point in time.

    `price_map`: dict[Model -> blended_price].
    Pareto-domination rule: a is dominated by b iff b.price <= a.price AND
    b.score >= a.score AND at least one is strict.
    """
    keep = set()
    for _, g in models_df.groupby("oom"):
        g = g.copy()
        g["price"] = g["Model"].map(price_map)
        g = g[(g["price"].notna()) & (g["price"] > 0)]
        for b in BENCH_COLS:
            sub = g[["Model", "release_date", "price", b]].dropna()
            if sub.empty:
                continue
            sub = sub.sort_values("release_date")
            for date in sub["release_date"].unique():
                avail = sub[sub["release_date"] <= date]
                if avail.empty:
                    continue
                prices = avail["price"].to_numpy()
                scores = avail[b].to_numpy()
                models = avail["Model"].tolist()
                for i in range(len(avail)):
                    dominated = False
                    for j in range(len(avail)):
                        if i == j:
                            continue
                        if (prices[j] <= prices[i] and scores[j] >= scores[i]
                                and (prices[j] < prices[i] or scores[j] > scores[i])):
                            dominated = True
                            break
                    if not dominated:
                        keep.add(models[i])
    return keep


def regress_with_pvalue(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return None
    res = stats.linregress(x, y)
    return {
        "slope": res.slope, "intercept": res.intercept,
        "p_value": res.pvalue, "r2": res.rvalue ** 2,
        "stderr": res.stderr, "n": len(x),
    }


def fit_multivar_log_price(panel, log_param_col):
    """Fit log10(price) = b0 + b1*time_years + b2*log10(params).

    Uses statsmodels-free OLS via numpy.linalg.lstsq, then computes per-coef
    standard errors and p-values."""
    g = panel.dropna(subset=["blended_price", log_param_col, "t_years"]).copy()
    g = g[g["blended_price"] > 0]
    y = np.log10(g["blended_price"].values)
    X = np.column_stack([
        np.ones(len(g)),
        g["t_years"].values,
        g[log_param_col].values,
    ])
    n, k = X.shape
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ coef
    resid = y - yhat
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - rss / tss if tss > 0 else np.nan
    sigma2 = rss / (n - k)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tstats = coef / se
    pvals = 2 * (1 - stats.t.cdf(np.abs(tstats), df=n - k))
    return {
        "coef": coef, "se": se, "t": tstats, "p": pvals,
        "r2": r2, "n": n, "data": g,
    }


def is_pareto_frontier_price_score(models_df, rd_prices):
    """Repo-style Pareto frontier per benchmark: for each release date, keep
    models that, at the moment of release, are not dominated on (price, score)
    by any prior-or-same-date model. Union across benchmarks.
    `rd_prices` must have ['Model','blended_price']."""
    price_map = rd_prices.set_index("Model")["blended_price"].to_dict()
    keep = set()
    for b in BENCH_COLS:
        sub = models_df[["Model", "release_date", b]].dropna().copy()
        sub["price"] = sub["Model"].map(price_map)
        sub = sub.dropna(subset=["price"])
        if sub.empty:
            continue
        # higher score = better, lower price = better
        sub = sub.sort_values("release_date")
        frontier_so_far = []  # list of dicts with price, score, model
        for _, row in sub.iterrows():
            score, price, model = row[b], row["price"], row["Model"]
            dominated = False
            for f in frontier_so_far:
                if (f["score"] >= score and f["price"] <= price
                    and (f["score"] > score or f["price"] < price)):
                    dominated = True
                    break
            if not dominated:
                keep.add(model)
                # Drop existing entries dominated by this new model
                new_frontier = []
                for f in frontier_so_far:
                    if (score >= f["score"] and price <= f["price"]
                        and (score > f["score"] or price < f["price"])):
                        continue
                    new_frontier.append(f)
                new_frontier.append({"price": price, "score": score, "model": model})
                frontier_so_far = new_frontier
    return keep


def build_panel(df, param_kind, filter_kind="bench_in_class"):
    """param_kind: 'total' | 'active'. filter_kind: 'bench_in_class' (our
    original per-OOM benchmark frontier) or 'pareto_price_score' (repo-style
    Pareto frontier of price+score, union across benchmarks)."""
    if param_kind == "total":
        df["param_for_oom"] = df["Parameters"]
    elif param_kind == "active":
        df["param_for_oom"] = df["Known Active Parameters"].fillna(df["Parameters"])
    else:
        raise ValueError(param_kind)
    df["oom"] = df["param_for_oom"].apply(assign_oom_label)

    elig = df[df["oom"].notna() & df["release_date"].notna()].copy()
    elig = elig[elig[BENCH_COLS].notna().any(axis=1)]

    if filter_kind == "bench_in_class":
        frontier = is_frontier_in_class(elig)
    elif filter_kind == "pareto_price_score":
        rd_prices_all = get_release_date_price(df)
        frontier = is_pareto_frontier_price_score(elig, rd_prices_all)
    else:
        raise ValueError(filter_kind)

    kept = elig[elig["Model"].isin(frontier)][
        ["Model", "oom", "param_for_oom", "Parameters", "Known Active Parameters"]
    ].copy()
    rd_prices = get_release_date_price(df)
    panel = rd_prices.merge(kept, on="Model", how="inner")
    panel = panel.rename(columns={"release_date": "date"})
    t0 = panel["date"].min()
    panel["t_years"] = (panel["date"] - t0).dt.days / 365.25
    panel["t0"] = t0
    return panel, len(elig), len(frontier)


def make_plots(panel, suffix, param_label, param_col_for_x):
    """suffix: '_total' or '_active'. param_col_for_x: which column gives the
    param-count to plot on x-axis for plot 3 (and 3D)."""
    oom_order = ["1-10B", "10-100B", "100-1000B"]
    colors = {"1-10B": "#1f77b4", "10-100B": "#d62728", "100-1000B": "#2ca02c"}
    t0 = panel["t0"].iloc[0]

    # -- Plot 1: linear price vs time
    fig, ax = plt.subplots(figsize=(9, 6))
    regs_linear = {}
    for oom in oom_order:
        g = panel[panel["oom"] == oom]
        if g.empty:
            continue
        ax.scatter(g["date"], g["blended_price"], s=22, alpha=0.65,
                   color=colors[oom], label=f"{oom} (n={len(g)})")
        r = regress_with_pvalue(g["t_years"], g["blended_price"])
        regs_linear[oom] = r
        if r is not None:
            xs = np.linspace(g["t_years"].min(), g["t_years"].max(), 50)
            ys = r["intercept"] + r["slope"] * xs
            xs_dt = [t0 + pd.Timedelta(days=365.25 * v) for v in xs]
            ax.plot(xs_dt, ys, color=colors[oom], linewidth=2)
    ax.set_xlabel("Release date")
    ax.set_ylabel("Blended price (USD / 1M tokens)")
    ax.set_title(f"Frontier-model price vs release date ({param_label})\n"
                 "blended price = (3·input + output)/4")
    ax.legend(title=f"{param_label} OOM")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"price_vs_time_by_oom{suffix}.png", dpi=160)
    plt.close(fig)

    # -- Plot 2: log10 price vs time
    fig, ax = plt.subplots(figsize=(9, 6))
    regs_log = {}
    for oom in oom_order:
        g = panel[panel["oom"] == oom].copy()
        g = g[g["blended_price"] > 0]
        if g.empty:
            continue
        g["log_price"] = np.log10(g["blended_price"])
        ax.scatter(g["date"], g["log_price"], s=22, alpha=0.65,
                   color=colors[oom], label=f"{oom} (n={len(g)})")
        r = regress_with_pvalue(g["t_years"], g["log_price"])
        regs_log[oom] = r
        if r is not None:
            xs = np.linspace(g["t_years"].min(), g["t_years"].max(), 50)
            ys = r["intercept"] + r["slope"] * xs
            xs_dt = [t0 + pd.Timedelta(days=365.25 * v) for v in xs]
            ax.plot(xs_dt, ys, color=colors[oom], linewidth=2)
    ax.set_xlabel("Release date")
    ax.set_ylabel("log10(blended price USD / 1M tokens)")
    ax.set_title(f"Frontier-model log-price vs release date ({param_label})")
    ax.legend(title=f"{param_label} OOM")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"logprice_vs_time_by_oom{suffix}.png", dpi=160)
    plt.close(fig)

    # -- Plot 3: price vs raw param count, no stratification
    by_model = panel[["Model", param_col_for_x, "blended_price"]].dropna()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(by_model[param_col_for_x], by_model["blended_price"], s=24, alpha=0.7, color="#444444")
    r3 = regress_with_pvalue(by_model[param_col_for_x], by_model["blended_price"])
    if r3 is not None:
        xs = np.linspace(by_model[param_col_for_x].min(), by_model[param_col_for_x].max(), 50)
        ys = r3["intercept"] + r3["slope"] * xs
        ax.plot(xs, ys, color="#d62728", linewidth=2,
                label=(f"slope={r3['slope']:.4g} $/M-tok per B params\n"
                       f"R²={r3['r2']:.3f}, p={r3['p_value']:.2e}, n={r3['n']}"))
    ax.set_xlabel(f"{param_label} (billions)")
    ax.set_ylabel("Release-date blended price (USD / 1M tokens)")
    ax.set_title(f"Price vs raw parameter count ({param_label}, frontier models)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / f"price_vs_params_no_strat{suffix}.png", dpi=160)
    plt.close(fig)

    # -- Plot 4: 3D log10(price) ~ time + log10(params)
    panel_3d = panel.copy()
    panel_3d["log_params"] = np.log10(panel_3d[param_col_for_x])
    fit = fit_multivar_log_price(panel_3d, "log_params")
    g = fit["data"]
    coef = fit["coef"]
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(g["t_years"], g["log_params"], np.log10(g["blended_price"]),
               s=40, alpha=0.8, color="#1f77b4", edgecolor="black", linewidth=0.4)
    tg = np.linspace(g["t_years"].min(), g["t_years"].max(), 25)
    pg = np.linspace(g["log_params"].min(), g["log_params"].max(), 25)
    TG, PG = np.meshgrid(tg, pg)
    ZG = coef[0] + coef[1] * TG + coef[2] * PG
    ax.plot_surface(TG, PG, ZG, alpha=0.35, color="#d62728", edgecolor="none")
    ax.set_xlabel(f"Years since {t0.date()}", labelpad=10)
    ax.set_ylabel(f"log10({param_label} in B)", labelpad=10)
    ax.set_zlabel("log10(blended price USD / 1M tokens)", labelpad=10)
    ax.view_init(elev=20, azim=-60)
    title_lines = [
        f"3D fit: log10(price) ~ time + log10({param_label})",
        f"intercept={coef[0]:+.3f}    time slope={coef[1]:+.3f} log10$/yr (p={fit['p'][1]:.2e})",
        f"log10(params) slope={coef[2]:+.3f} log10$/decade (p={fit['p'][2]:.2e})    R²={fit['r2']:.3f}, n={fit['n']}",
    ]
    ax.set_title("\n".join(title_lines), fontsize=11)
    fig.savefig(OUT / f"3d_logprice_time_logparams{suffix}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return regs_linear, regs_log, r3, fit


def print_summary(label, regs_linear, regs_log, r3, fit3d):
    print(f"\n========== {label} ==========")
    print("\n  price ~ time (per OOM):")
    for oom in ["1-10B", "10-100B", "100-1000B"]:
        r = regs_linear.get(oom)
        if r is None:
            print(f"    {oom}: insufficient data"); continue
        print(f"    {oom}: slope={r['slope']:.4g} $/M-tok/yr, "
              f"p={r['p_value']:.3e}, R²={r['r2']:.3f}, n={r['n']}")
    print("\n  log10(price) ~ time (per OOM):")
    for oom in ["1-10B", "10-100B", "100-1000B"]:
        r = regs_log.get(oom)
        if r is None:
            print(f"    {oom}: insufficient data"); continue
        af = 10 ** r["slope"]
        print(f"    {oom}: slope={r['slope']:.4g} log10($)/yr (×{af:.3f}/yr), "
              f"p={r['p_value']:.3e}, R²={r['r2']:.3f}, n={r['n']}")
    print("\n  price ~ raw param count (no strat):")
    if r3 is None:
        print("    insufficient data")
    else:
        print(f"    slope={r3['slope']:.4g} $/M-tok per B params, "
              f"intercept={r3['intercept']:.4g}, R²={r3['r2']:.4f}, "
              f"p={r3['p_value']:.3e}, n={r3['n']}")
    print("\n  3D fit log10(price) ~ time + log10(params):")
    coef, p = fit3d["coef"], fit3d["p"]
    print(f"    intercept = {coef[0]:+.4g}  (p={p[0]:.2e})")
    print(f"    time      = {coef[1]:+.4g} log10($)/yr   (p={p[1]:.2e})")
    print(f"    log10(p)  = {coef[2]:+.4g} log10($)/dec  (p={p[2]:.2e})")
    print(f"    R²={fit3d['r2']:.4f}, n={fit3d['n']}")


def compute_release_to_first_price_gap(df):
    """For each model with a release date and at least one monthly price entry,
    returns:
      * raw_gap_days   = first_price_month_start - release_date  (can be negative,
                         primarily due to column-labeling: monthly columns are
                         dated M/1/YYYY but capture prices anywhere in that month)
      * month_aligned_gap_days = first_price_month_start - release_month_start
                         (negative iff the price truly predates release calendar
                         month).
    """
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

    rows = []
    for _, row in df.iterrows():
        rd = row["release_date"]
        if pd.isna(rd):
            continue
        first = None
        for (y, m) in months:
            cols = pairs[(y, m)]
            if "input" in cols and pd.notna(row[cols["input"]]):
                first = pd.Timestamp(year=y, month=m, day=1)
                break
        if first is None:
            continue
        rd_month_start = pd.Timestamp(year=rd.year, month=rd.month, day=1)
        rows.append({
            "Model": row["Model"],
            "raw_gap_days": (first - rd).days,
            "month_aligned_gap_days": (first - rd_month_start).days,
        })
    return pd.DataFrame(rows)


def main():
    df_raw = pd.read_csv(DATA)
    df_raw["release_date"] = df_raw["Release Date"].apply(parse_release)
    for b in BENCH_COLS:
        df_raw[b] = df_raw[b].apply(parse_score)

    # Apply manual corrections that hold across every variant
    for model_name, new_date in RELEASE_DATE_OVERRIDES.items():
        mask = df_raw["Model"] == model_name
        if mask.any():
            df_raw.loc[mask, "Release Date"] = new_date
            df_raw.loc[mask, "release_date"] = parse_release(new_date)
            print(f"release-date fix: {model_name} -> {new_date}")
    for model_name, cols in NULL_MONTHLY_ENTRIES.items():
        mask = df_raw["Model"] == model_name
        if mask.any():
            for c in cols:
                if c in df_raw.columns:
                    df_raw.loc[mask, c] = np.nan
            print(f"nulled monthly entries for {model_name}: {cols}")
    for model_name, val in ACTIVE_PARAM_OVERRIDES.items():
        mask = df_raw["Model"] == model_name
        if mask.any():
            df_raw.loc[mask, "Known Active Parameters"] = val
            print(f"override: {model_name} active params -> {val}B")
    if DROP_MODELS_ALWAYS:
        before = len(df_raw)
        df_raw = df_raw[~df_raw["Model"].isin(DROP_MODELS_ALWAYS)].reset_index(drop=True)
        print(f"dropped always: {sorted(DROP_MODELS_ALWAYS)} ({before - len(df_raw)} row(s))")

    # Release-vs-first-price gap (using monthly columns, all models)
    gap_df = compute_release_to_first_price_gap(df_raw)
    if not gap_df.empty:
        raw = gap_df["raw_gap_days"].to_numpy()
        ma = gap_df["month_aligned_gap_days"].to_numpy()
        print("\nRelease -> first monthly-price datapoint (days):")
        print(f"  n={len(gap_df)} models w/ monthly entries")
        print(f"  raw gap (column M/1 minus release date): "
              f"mean={raw.mean():+.1f}, median={np.median(raw):+.1f}, "
              f"min={raw.min()}, max={raw.max()}")
        print(f"  month-aligned gap (first price month - release month): "
              f"mean={ma.mean():+.1f}, median={np.median(ma):+.1f}, "
              f"min={ma.min()}, max={ma.max()}")
        print(f"  released BEFORE first datapoint (raw gap > 0): {(raw > 0).sum()}")
        print(f"  first price recorded same month or earlier (raw <= 0): {(raw <= 0).sum()}")
        # Models with month-aligned gap < 0 are truly pre-release (calendar)
        true_pre = gap_df[gap_df["month_aligned_gap_days"] < 0].sort_values("month_aligned_gap_days")
        print(f"  truly pre-release (month-aligned gap < 0): {len(true_pre)}")
        if len(true_pre):
            for _, r in true_pre.head(10).iterrows():
                print(f"    {r['Model']}: aligned_gap={r['month_aligned_gap_days']}d, raw_gap={r['raw_gap_days']}d")

    for param_kind, filter_kind, suffix in [
        ("total",  "bench_in_class",     "_total"),
        ("active", "bench_in_class",     "_active"),
        ("total",  "pareto_price_score", "_total_pareto"),
        ("active", "pareto_price_score", "_active_pareto"),
    ]:
        df = df_raw.copy()
        if param_kind == "active" and DROP_MODELS_ACTIVE_ONLY:
            before = len(df)
            df = df[~df["Model"].isin(DROP_MODELS_ACTIVE_ONLY)].reset_index(drop=True)
            print(f"active-only drop: {sorted(DROP_MODELS_ACTIVE_ONLY)} ({before - len(df)} row(s))")
        panel, n_elig, n_frontier = build_panel(df, param_kind, filter_kind)
        label_kind = "Active params" if param_kind == "active" else "Total params"
        param_col = "param_for_oom" if param_kind == "active" else "Parameters"
        filt_label = "(repo Pareto frontier of price & benchmarks)" if filter_kind == "pareto_price_score" \
            else "(per-OOM benchmark frontier)"
        print(f"\n--- {param_kind.upper()} PARAMS, {filter_kind} ---")
        print(f"Eligible: {n_elig}, frontier: {n_frontier}, panel rows: {len(panel)}")
        print(panel["oom"].value_counts().to_string())
        regs_lin, regs_log, r3, fit3d = make_plots(
            panel, suffix, param_label=label_kind, param_col_for_x=param_col,
        )
        print_summary(f"{param_kind} params {filt_label}", regs_lin, regs_log, r3, fit3d)


if __name__ == "__main__":
    main()
