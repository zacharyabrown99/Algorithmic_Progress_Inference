"""Generate rotating GIFs of the 3D log10(price) ~ time + log10(params) fits.

Reuses the data-prep + multivariate fit from price_vs_time_by_param_oom.py,
then animates azimuth rotation and writes a GIF for each variant.
"""

from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from price_vs_time_by_param_oom import (
    ACTIVE_PARAM_OVERRIDES, BENCH_COLS, DROP_MODELS_ACTIVE_ONLY,
    DROP_MODELS_ALWAYS, build_panel, fit_multivar_log_price, parse_release,
    parse_score,
)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "new_econ_eval.csv"
OUT = Path(__file__).resolve().parent

N_FRAMES = 72        # 5° per frame
INTERVAL_MS = 160    # 160ms per frame -> ~11.5s per full rotation
DPI = 110


def make_gif(panel, suffix, param_label, param_col_for_x):
    panel = panel.copy()
    panel["log_params"] = np.log10(panel[param_col_for_x])
    fit = fit_multivar_log_price(panel, "log_params")
    g = fit["data"]
    coef = fit["coef"]
    t0 = panel["t0"].iloc[0]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(g["t_years"], g["log_params"], np.log10(g["blended_price"]),
               s=32, alpha=0.85, color="#1f77b4", edgecolor="black", linewidth=0.4)

    tg = np.linspace(g["t_years"].min(), g["t_years"].max(), 25)
    pg = np.linspace(g["log_params"].min(), g["log_params"].max(), 25)
    TG, PG = np.meshgrid(tg, pg)
    ZG = coef[0] + coef[1] * TG + coef[2] * PG
    ax.plot_surface(TG, PG, ZG, alpha=0.32, color="#d62728", edgecolor="none")

    ax.set_xlabel(f"Years since {t0.date()}", labelpad=8)
    ax.set_ylabel(f"log10({param_label} in B)", labelpad=8)
    ax.set_zlabel("log10(blended price USD/1M tok)", labelpad=8)
    title_lines = [
        f"log10(price) ~ time + log10({param_label})",
        f"time={coef[1]:+.3f} log10$/yr (p={fit['p'][1]:.2e})    "
        f"log10(p)={coef[2]:+.3f} log10$/dec (p={fit['p'][2]:.2e})",
        f"R²={fit['r2']:.3f}, n={fit['n']}",
    ]
    ax.set_title("\n".join(title_lines), fontsize=10)

    def update(frame):
        ax.view_init(elev=22, azim=frame * (360 / N_FRAMES))
        return []

    anim = animation.FuncAnimation(fig, update, frames=N_FRAMES, interval=INTERVAL_MS, blit=False)
    out_path = OUT / f"3d_logprice_time_logparams{suffix}.gif"
    anim.save(out_path, writer=animation.PillowWriter(fps=1000 // INTERVAL_MS), dpi=DPI)
    plt.close(fig)
    print(f"wrote {out_path}")


def main():
    df_raw = pd.read_csv(DATA)
    df_raw["release_date"] = df_raw["Release Date"].apply(parse_release)
    for b in BENCH_COLS:
        df_raw[b] = df_raw[b].apply(parse_score)
    for model_name, val in ACTIVE_PARAM_OVERRIDES.items():
        m = df_raw["Model"] == model_name
        if m.any():
            df_raw.loc[m, "Known Active Parameters"] = val
    df_raw = df_raw[~df_raw["Model"].isin(DROP_MODELS_ALWAYS)].reset_index(drop=True)

    for kind, filter_kind, suffix, param_col, label in [
        ("total",  "bench_in_class",     "_total",         "Parameters",    "Total params"),
        ("active", "bench_in_class",     "_active",        "param_for_oom", "Active params"),
        ("total",  "pareto_price_score", "_total_pareto",  "Parameters",    "Total params"),
        ("active", "pareto_price_score", "_active_pareto", "param_for_oom", "Active params"),
    ]:
        df = df_raw.copy()
        if kind == "active":
            df = df[~df["Model"].isin(DROP_MODELS_ACTIVE_ONLY)].reset_index(drop=True)
        panel, _, _ = build_panel(df, kind, filter_kind)
        make_gif(panel, suffix, label, param_col)


if __name__ == "__main__":
    main()
