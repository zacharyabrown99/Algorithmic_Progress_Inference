"""
Price-per-million-tokens trends over time, stratified by parameter-count OOM.

Filters: include a model only if it is top-scoring on at least one benchmark
within its parameter OOM class among models released on or before its own
release date (i.e. it was a Pareto-leader on at least one benchmark in its
class at some moment in time).

Outputs three plots:
  1. price/M tokens vs time, stratified by param OOM (linear)
  2. log10(price/M tokens) vs time, stratified by param OOM
  3. price/M tokens vs parameter count (no time, no stratification)

Also writes regression coefficients and significance levels to stdout.
"""

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data" / "new_econ_eval.csv"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

BENCHMARK_COLS = [
    "Artificial Analysis\r\n Intelligence Index",
    "MMLU-Pro (Reasoning & Knowledge)",
    "GPQA Diamond (Scientific Reasoning)",
    "Humanity's Last Exam (Reasoning & Knowledge)",
    "LiveCodeBench (Coding)",
    "SciCode (Coding)",
    "HumanEval (Coding)",
    "MATH-500 (Quantitative Reasoning)",
    "AIME 2024 (Competition Math)",
    "Multilingual Index (Artificial Analysis)",
    "Chatbot Arena",
    "IFBench",
    "LCR",
    "Terminal-Bench Hard",
    "___-Bench Telecom",
]

# Use the repo's standard 3:1 input:output blend
INPUT_WEIGHT = 3.0
OUTPUT_WEIGHT = 1.0
DENOM = INPUT_WEIGHT + OUTPUT_WEIGHT


def parse_release_date(x):
    if pd.isna(x):
        return pd.NaT
    return pd.to_datetime(x, format="%m/%d/%y", errors="coerce")


def oom_label(p):
    """Bin parameters (in billions) by OOM."""
    if pd.isna(p) or p <= 0:
        return None
    o = int(np.floor(np.log10(p)))
    # buckets: <1B, 1-10B, 10-100B, 100-1000B, >=1000B
    if o <= -1:
        return "<1B"
    if o == 0:
        return "1-10B"
    if o == 1:
        return "10-100B"
    if o == 2:
        return "100-1000B"
    return ">=1000B"


OOM_ORDER = ["<1B", "1-10B", "10-100B", "100-1000B", ">=1000B"]


def main():
    df = pd.read_csv(DATA)
    df["release_dt"] = df["Release Date"].apply(parse_release_date)
    df["param_oom"] = df["Parameters"].apply(oom_label)

    # ---- top-model filter ----
    # A model M qualifies if, for at least one benchmark, M is the maximum
    # scorer in its parameter-OOM class among models released on or before M's
    # own release date.
    keep = pd.Series(False, index=df.index)
    for oom, sub in df.groupby("param_oom"):
        if oom is None:
            continue
        sub = sub.dropna(subset=["release_dt"])
        for bench in BENCHMARK_COLS:
            if bench not in sub.columns:
                continue
            s = sub[[bench, "release_dt"]].copy()
            s[bench] = pd.to_numeric(s[bench], errors="coerce")
            s = s.dropna()
            if s.empty:
                continue
            s = s.sort_values("release_dt")
            running_max = -np.inf
            for idx, row in s.iterrows():
                if row[bench] > running_max:
                    running_max = row[bench]
                    keep.loc[idx] = True

    qual = df[keep & df["param_oom"].notna()].copy()
    print(f"Qualifying models: {len(qual)}")

    # ---- reshape monthly price columns to long format ----
    pat = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})\s+(input|output)\s+price$")
    rows = []
    for _, r in qual.iterrows():
        # collect monthly prices
        per_month = {}  # date -> {input, output}
        for col, val in r.items():
            m = pat.match(str(col))
            if not m:
                continue
            mm, dd, yy, kind = m.group(1), m.group(2), m.group(3), m.group(4)
            try:
                d = pd.Timestamp(year=int(yy), month=int(mm), day=int(dd))
            except Exception:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                continue
            if pd.isna(v):
                continue
            per_month.setdefault(d, {})[kind] = v
        for d, kv in per_month.items():
            if "input" in kv and "output" in kv:
                blended = (
                    INPUT_WEIGHT * kv["input"] + OUTPUT_WEIGHT * kv["output"]
                ) / DENOM
                if blended <= 0:
                    continue
                rows.append(
                    {
                        "Model": r["Model"],
                        "param_oom": r["param_oom"],
                        "Parameters": r["Parameters"],
                        "release_dt": r["release_dt"],
                        "month": d,
                        "blended_price": blended,
                    }
                )

    long = pd.DataFrame(rows)
    print(f"Long-format rows: {len(long)}")
    print(long.groupby("param_oom").size())

    # ---- plot 1: linear price vs time ----
    plot_price_vs_time(long, log=False, out=OUT / "price_vs_time_linear.png")
    # ---- plot 2: log price vs time ----
    plot_price_vs_time(long, log=True, out=OUT / "price_vs_time_log.png")
    # ---- plot 3: price vs parameter count, no time, no stratification ----
    plot_price_vs_params(long, out=OUT / "price_vs_params.png")


def fit_and_summarize(t_days, y):
    """Linear regression. Returns slope, intercept, p, n."""
    if len(t_days) < 2:
        return None
    res = stats.linregress(t_days, y)
    return res


def plot_price_vs_time(long, log, out):
    fig, ax = plt.subplots(figsize=(10, 6.5))
    cmap = plt.get_cmap("tab10")
    summaries = []
    present = [o for o in OOM_ORDER if o in long["param_oom"].unique()]
    for i, oom in enumerate(present):
        sub = long[long["param_oom"] == oom].copy()
        if sub.empty:
            continue
        color = cmap(i)
        # x = days since min date in dataset (for sane slope units)
        t0 = long["month"].min()
        sub["t_days"] = (sub["month"] - t0).dt.days.astype(float)
        y = np.log10(sub["blended_price"]) if log else sub["blended_price"].values
        if log:
            y = np.log10(sub["blended_price"].values)
        else:
            y = sub["blended_price"].values
        ax.scatter(sub["month"], y, s=14, alpha=0.55, color=color, label=None)

        res = fit_and_summarize(sub["t_days"].values, y)
        if res is None:
            continue
        # convert slope to per-year
        slope_per_year = res.slope * 365.25
        # plot fit line over observed range
        xs = np.linspace(sub["t_days"].min(), sub["t_days"].max(), 50)
        ys = res.intercept + res.slope * xs
        xs_dt = [t0 + pd.Timedelta(days=float(x)) for x in xs]
        ax.plot(xs_dt, ys, color=color, lw=2)

        sig = significance_stars(res.pvalue)
        unit = "log10($)/yr" if log else "$/yr"
        label = (
            f"{oom}  (n={len(sub)}, slope={slope_per_year:.3g} {unit}, "
            f"p={res.pvalue:.2g}{sig})"
        )
        # add colored proxy for legend
        ax.plot([], [], color=color, marker="o", lw=2, label=label)
        summaries.append(
            {
                "param_oom": oom,
                "n": len(sub),
                "slope_per_day": res.slope,
                "slope_per_year": slope_per_year,
                "intercept": res.intercept,
                "p_value": res.pvalue,
                "r_squared": res.rvalue ** 2,
            }
        )

    ax.set_xlabel("Date")
    ylabel = (
        "log10(blended price USD / 1M tokens)" if log else "blended price USD / 1M tokens"
    )
    ax.set_ylabel(ylabel)
    ax.set_title(
        "Inference price per 1M tokens over time, by parameter-count OOM\n"
        "(top-on-at-least-one-benchmark-in-class filter; 3:1 input:output blend)"
    )
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"\n=== {'log10' if log else 'linear'} price vs time ===")
    print(pd.DataFrame(summaries).to_string(index=False))
    print(f"saved {out}")


def significance_stars(p):
    if p < 0.001:
        return " ***"
    if p < 0.01:
        return " **"
    if p < 0.05:
        return " *"
    if p < 0.1:
        return " ."
    return ""


def plot_price_vs_params(long, out):
    # use most-recent observation per model so each model contributes once
    latest = (
        long.sort_values("month").groupby("Model").tail(1).reset_index(drop=True)
    )
    x = latest["Parameters"].values.astype(float)
    y = latest["blended_price"].values.astype(float)
    res = stats.linregress(x, y)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(x, y, s=22, alpha=0.7, color="tab:blue")
    xs = np.linspace(x.min(), x.max(), 100)
    ys = res.intercept + res.slope * xs
    ax.plot(
        xs,
        ys,
        color="tab:red",
        lw=2,
        label=(
            f"linear fit\n"
            f"slope = {res.slope:.4g} (USD/1M tokens) per B params\n"
            f"R^2 = {res.rvalue ** 2:.3f}, p = {res.pvalue:.2g}"
        ),
    )
    ax.set_xlabel("Parameter count (billions)")
    ax.set_ylabel("blended price USD / 1M tokens (most recent observation)")
    ax.set_title("Price per 1M tokens vs parameter count (top-models filter, no time)")
    ax.legend(loc="best", fontsize=10)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("\n=== price vs parameters (linear, no time, no stratification) ===")
    print(
        f"n={len(x)}, slope={res.slope:.6g} USD/M-tokens per B params, "
        f"intercept={res.intercept:.4g}, R^2={res.rvalue ** 2:.4f}, "
        f"p={res.pvalue:.4g}"
    )
    print(f"saved {out}")


if __name__ == "__main__":
    main()
