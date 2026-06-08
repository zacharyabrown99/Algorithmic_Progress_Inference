"""
Does within-model price decline change shape over a model's life?

Mechanism test:
  - Pricing-power erosion  -> decline is FRONT-LOADED: fast right after release
    (while near the frontier), flattening as the model commoditizes -> convex
    log-price path (age^2 > 0), decline rate falling with age / with distance
    below the price-capability frontier.
  - Steady inference-efficiency gains -> decline roughly CONSTANT over the
    model's life -> ~linear log-price path (age^2 ~ 0), decline ~ flat in age.

Part 1: k-month rolling-window decline profile by model age (k=3 default).
Part 2: within-model curvature regression log10(price) ~ age + age^2 + model FE.
Part 3: distance-to-frontier interaction (lagged distance -> subsequent decline).

Uses monthly columns only (forward-filled), with the same data corrections.

DATA CAVEAT (do not lose this): the curvature/decline is identified only off
models observed at >=2 time points; most models (and nearly all proprietary
ones) are single-observation and carry no within-model signal. See
within_model_price_decline.py / within_decline_by_provider.py for the counts.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from price_vs_time_by_param_oom import (
    DATA, NULL_MONTHLY_ENTRIES, RELEASE_DATE_OVERRIDES, parse_release, parse_score,
)
from within_model_price_decline import build_monthly_blended, to_num

CAP_COL = "GPQA Diamond (Scientific Reasoning)"  # best-covered single capability axis
K = 3  # window length in months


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
    df["cap"] = df[CAP_COL].apply(parse_score)

    raw, ff, dates = build_monthly_blended(df)
    date_set = set(dates)

    models = {}
    for idx in df.index:
        rec = raw.loc[idx]
        present = rec[rec.notna() & (rec > 0)]
        if present.empty:
            continue
        m0, last_rec = present.index.min(), present.index.max()
        rd = df.loc[idx, "release_date"]
        born_in_window = (pd.notna(rd) and months_between(pd.Timestamp(rd.year, rd.month, 1), m0) <= 1
                          and rd >= dates[0])
        models[df.loc[idx, "Model"]] = {
            "idx": idx, "m0": m0, "last_rec": last_rec, "row": ff.loc[idx],
            "cap": df.loc[idx, "cap"], "born_in_window": bool(born_in_window),
        }

    def price_at(info, target):
        return info["row"][target] if target in date_set else np.nan

    # ---------- Part 1: age-binned k-month decline profile ----------
    def profile(subset_models, label):
        print(f"\n=== Part 1: {K}-month decline by model age — {label} ===")
        print(f"{'age window (mo)':<16}{'n':>5}{'median Δlog':>13}{'median %drop':>14}"
              f"{'mean %drop':>12}{'% declining':>13}{'ann.factor':>12}")
        edges = [(a, a + K) for a in range(0, 27, K)]
        for a, b in edges:
            deltas, pcts, decl = [], [], 0
            for info in subset_models:
                if months_between(info["m0"], info["last_rec"]) < b:
                    continue  # need coverage through window end
                ta = info["m0"] + pd.DateOffset(months=a)
                tb = info["m0"] + pd.DateOffset(months=b)
                ta = pd.Timestamp(ta.year, ta.month, 1)
                tb = pd.Timestamp(tb.year, tb.month, 1)
                p0, p1 = price_at(info, ta), price_at(info, tb)
                if pd.isna(p0) or pd.isna(p1) or p0 <= 0 or p1 <= 0:
                    continue
                d = np.log10(p0) - np.log10(p1)  # >0 means price fell
                deltas.append(d)
                pcts.append((1 - p1 / p0) * 100)
                decl += int(p1 < p0 - 1e-9)
            if len(deltas) < 3:
                print(f"{a:>3}-{b:<11}{len(deltas):>5}   (too few)")
                continue
            deltas = np.array(deltas); pcts = np.array(pcts)
            med_d = np.median(deltas)
            ann = 10 ** (-(med_d / K) * 12)  # annualized factor from median monthly logΔ
            print(f"{a:>3}-{b:<11}{len(deltas):>5}{med_d:>13.4f}{np.median(pcts):>13.1f}%"
                  f"{pcts.mean():>11.1f}%{decl/len(deltas)*100:>12.0f}%{ann:>12.3f}")

    all_models = list(models.values())
    born = [m for m in all_models if m["born_in_window"]]
    profile(all_models, f"all models w/ monthly data (n={len(all_models)})")
    profile(born, f"models born during tracking window (true age, n={len(born)})")

    # ---------- Part 2: within-model curvature regression ----------
    rows = []
    for name, info in models.items():
        win = info["row"]
        win = win[(win.index >= info["m0"]) & (win.index <= info["last_rec"])]
        win = win[win.notna() & (win > 0)]
        if len(win) < 2:
            continue
        for d, p in win.items():
            rows.append({"Model": name, "age_yr": months_between(info["m0"], d) / 12.0,
                         "logp": np.log10(p)})
    panel = pd.DataFrame(rows)
    print(f"\n=== Part 2: curvature  log10(price) ~ age + age^2 + model FE  (n_obs={len(panel)}) ===")
    fe = smf.ols("logp ~ age_yr + I(age_yr**2) + C(Model)", data=panel).fit()
    for term in ["age_yr", "I(age_yr ** 2)"]:
        b, p, ci = fe.params[term], fe.pvalues[term], fe.conf_int().loc[term]
        print(f"  {term:<16} = {b:+.4f}  (p={p:.3e}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}])")
    print(f"  -> age^2 > 0 means convex (front-loaded decline); ~0 means steady.")

    # Plot: within-model (de-meaned) log price vs age, with fitted convex curve
    b1, b2 = fe.params["age_yr"], fe.params["I(age_yr ** 2)"]
    panel["logp_dm"] = panel["logp"] - panel.groupby("Model")["logp"].transform("mean")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(panel["age_yr"], panel["logp_dm"], s=12, alpha=0.35, color="#1f77b4",
               label="within-model obs (model-demeaned)")
    xs = np.linspace(0, panel["age_yr"].max(), 100)
    curve = b1 * xs + b2 * xs ** 2
    ax.plot(xs, curve - curve[0], color="#d62728", lw=2.5,
            label=f"fitted: {b1:+.2f}·age {b2:+.2f}·age²")
    turn = -b1 / (2 * b2)
    ax.axvline(turn, ls="--", color="gray", alpha=0.7, label=f"min at age≈{turn:.2f} yr")
    ax.set_xlabel("Model age (years since first listing)")
    ax.set_ylabel("log10(price), model-demeaned")
    ax.set_title("Within-model price path is convex → decline is front-loaded\n"
                 "(fast near release, flattening as the model leaves the frontier)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("within_decline_profile.png", dpi=160)
    plt.close(fig)
    print("  wrote within_decline_profile.png")
    # instantaneous annualized decline at a few ages
    for age in (0.0, 0.25, 0.5, turn):
        slope = b1 + 2 * b2 * age
        print(f"    age {age:.2f}yr: d(logP)/dt={slope:+.3f}/yr -> x{10**slope:.2f}/yr "
              f"({(1-10**slope)*100:+.0f}%/yr)")

    # ---------- Part 3: distance-to-frontier -> subsequent decline ----------
    # At each month t, frontier(c) = min forward-filled price among models available
    # (m0<=t<=last_rec) with capability >= c. distance_i,t = log10(price/frontier).
    cap_map = {n: i["cap"] for n, i in models.items() if pd.notna(i["cap"])}
    drows = []
    for t in dates:
        avail = []
        for n, info in models.items():
            if n not in cap_map:
                continue
            if info["m0"] <= t <= info["last_rec"]:
                p = price_at(info, t)
                if pd.notna(p) and p > 0:
                    avail.append((n, cap_map[n], p))
        for n, capn, pn in avail:
            # cheapest price among models at-least-as-capable, available now
            comp = [p for (_, c2, p) in avail if c2 >= capn - 1e-9]
            if not comp:
                continue
            front = min(comp)
            drows.append({"Model": n, "t": t, "dist": np.log10(pn / front), "logp": np.log10(pn)})
    dd = pd.DataFrame(drows)
    # subsequent k-month decline keyed to window start
    recs = []
    for n, info in models.items():
        sub = dd[dd["Model"] == n].sort_values("t")
        for _, r in sub.iterrows():
            tb = pd.Timestamp((r["t"] + pd.DateOffset(months=K)).year,
                              (r["t"] + pd.DateOffset(months=K)).month, 1)
            if months_between(info["m0"], info["last_rec"]) < months_between(info["m0"], tb):
                continue
            p1 = price_at(info, tb)
            if pd.isna(p1) or p1 <= 0:
                continue
            recs.append({"Model": n, "dist_start": r["dist"],
                         "decline": r["logp"] - np.log10(p1),
                         "age_yr": months_between(info["m0"], r["t"]) / 12.0})
    rr = pd.DataFrame(recs)
    print(f"\n=== Part 3: subsequent {K}-mo decline ~ distance-to-frontier  (n_obs={len(rr)}, "
          f"models={rr['Model'].nunique() if len(rr) else 0}) ===")
    if len(rr) >= 20:
        m3 = smf.ols("decline ~ dist_start", data=rr).fit()
        for term in ["dist_start"]:
            b, p, ci = m3.params[term], m3.pvalues[term], m3.conf_int().loc[term]
            print(f"  pooled: decline ~ dist_start = {b:+.4f} (p={p:.3e}, CI [{ci[0]:+.4f},{ci[1]:+.4f}]), R2={m3.rsquared:.3f}")
        m3fe = smf.ols("decline ~ dist_start + C(Model)", data=rr).fit()
        b, p = m3fe.params["dist_start"], m3fe.pvalues["dist_start"]
        print(f"  +model FE: dist_start = {b:+.4f} (p={p:.3e})")
        print("  (user's hypothesis: NEGATIVE -> models far below frontier decline LESS)")
        # also raw correlation of decline with age as a cross-check
        ageb = smf.ols("decline ~ age_yr + C(Model)", data=rr).fit()
        print(f"  cross-check decline ~ age (FE): age_yr = {ageb.params['age_yr']:+.4f} "
              f"(p={ageb.pvalues['age_yr']:.3e})  [negative -> front-loaded]")
    else:
        print("  too few observations for a reliable fit.")


if __name__ == "__main__":
    main()
