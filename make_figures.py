"""Figures 1 and 2 of the paper.

Reads ``results/main/fit_quality.csv`` and ``results/main/bootstrap_ci.csv`` (written by
``baseline_eval.run_main``) and writes:

  - ``figures/bdg2_cv_drift.pdf``      CV(RMSE) of the static baseline, 2016 vs 2017
  - ``figures/bdg2_budget_curve.pdf``  detection rate vs per-building alert budget

Run::

    python make_figures.py [--png-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Embed TrueType (Type 42) fonts; arXiv and journal checks reject Type 3.
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 9,
        "axes.edgecolor": "#8a8986",
        "axes.labelcolor": "#0b0b0b",
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
    }
)

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "results" / "main"
FIGURES = ROOT / "figures"

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
# Categorical slots 1-4 of the reference palette, in fixed order (validated:
# adjacent CVD dE >= 9.1; aqua and yellow need visible labels, hence direct labels).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

METHODS = [
    # (code, label, marker, linestyle)
    ("static", "Static (implemented)", "o", "-"),
    ("rolling_refit", "Weekly refit", "s", "--"),
    ("drift_recal", "Validity test + re-level", "^", "-."),
    ("seasonal_naive", "Same-weekday median", "D", ":"),
]
BOUND_CV = 0.20


def _style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def cv_drift(fit: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    x_max = 0.8
    for (year, label), color, style in zip(
        ((2016, "2016 (fit year, in-sample)"), (2017, "2017 (out of sample)")),
        SERIES[:2],
        ("-", "--"),
        strict=True,
    ):
        cv = np.sort(fit[f"cv_rmse_{year}"].to_numpy(dtype=float))
        share = np.arange(1, cv.size + 1) / cv.size
        ax.step(cv, 100 * share, where="post", color=color, linewidth=1.6, linestyle=style,
                label=label)
        at_bound = 100 * np.mean(cv <= BOUND_CV)
        ax.plot([BOUND_CV], [at_bound], marker="o", markersize=5, color=color,
                markeredgecolor="white", markeredgewidth=1.0, zorder=4)
        ax.annotate(f"{at_bound:.0f}% of buildings", xy=(BOUND_CV, at_bound),
                    xytext=(8, -3 if year == 2016 else -12), textcoords="offset points",
                    fontsize=8, color=TEXT_PRIMARY)
    ax.axvline(BOUND_CV, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
    ax.text(BOUND_CV, 101, "Screening bound (0.20)", fontsize=8, color=TEXT_SECONDARY,
            ha="center", va="bottom")
    beyond = 100 * np.mean(fit["cv_rmse_2017"] > x_max)
    ax.text(x_max, 4, f"{beyond:.0f}% of buildings\nexceed {x_max:.1f} in 2017", fontsize=7.5,
            color=TEXT_SECONDARY, ha="right", va="bottom")
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, 100)
    ax.set_xlabel("CV(RMSE) of the static baseline (daily)")
    ax.set_ylabel("Buildings at or below (%)")
    _style(ax)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.18), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def budget_curve(ci: pd.DataFrame, out: Path) -> None:
    rows = ci[ci["metric"].str.startswith("detection_at_budget_")].copy()
    rows["budget"] = rows["metric"].str.removeprefix("detection_at_budget_").astype(float)
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    label_y = {}
    for (code, label, marker, style), color in zip(METHODS, SERIES, strict=True):
        m = rows[rows["method"] == code].sort_values("budget")
        x = 100 * m["budget"].to_numpy()
        ax.fill_between(x, 100 * m["lo"], 100 * m["hi"], color=color, alpha=0.18, linewidth=0)
        ax.plot(x, 100 * m["estimate"], color=color, linewidth=1.6, linestyle=style,
                marker=marker, markersize=5.5, markeredgecolor="white", markeredgewidth=0.8,
                label=label)
        label_y[label] = 100 * float(m["estimate"].iloc[-1])
    # Direct labels at the right end, nudged apart so they never overlap.
    placed: list[float] = []
    for label, y in sorted(label_y.items(), key=lambda kv: kv[1]):
        y_text = max([y, *(p + 3.2 for p in placed)])
        placed.append(y_text)
        ax.annotate(label, xy=(10, y), xytext=(11.5, y_text), fontsize=8, color=TEXT_PRIMARY,
                    va="center", textcoords="data")
    ax.set_xscale("log")
    ticks = [0.5, 1, 2, 5, 10]
    ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(0.42, 40)
    ax.set_ylim(25, 75)
    ax.set_xlabel("Per-building alert budget (share of unperturbed days that alert)")
    ax.set_ylabel("Injected anomalies detected (%)")
    _style(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--png-dir", type=Path, default=None, help="also write PNG previews")
    args = parser.parse_args()

    fit = pd.read_csv(EVAL / "fit_quality.csv")
    ci = pd.read_csv(EVAL / "bootstrap_ci.csv")
    FIGURES.mkdir(exist_ok=True)
    for name, draw, data in (
        ("bdg2_cv_drift", cv_drift, fit),
        ("bdg2_budget_curve", budget_curve, ci),
    ):
        draw(data, FIGURES / f"{name}.pdf")
        print(f"wrote {FIGURES / f'{name}.pdf'}")
        if args.png_dir:
            args.png_dir.mkdir(parents=True, exist_ok=True)
            plt.rcParams["savefig.dpi"] = 200
            draw(data, args.png_dir / f"{name}.png")


if __name__ == "__main__":
    main()
