"""Repeat the evaluation with a stronger baseline, TOWT, added (Section 4.4).

Same buildings, anomalies, scoring, and bootstrap as
``baseline_eval.run_main``; adds ``towt_static`` and ``towt_refit`` from
``baseline_eval.towt``. The question, the model, and how results are read
were fixed beforehand in ``results/towt/PLAN.md``.

    python -m baseline_eval.run_towt --bdg2-root data [--max-buildings 24]
"""
from __future__ import annotations

import os

# One BLAS thread per process: the pool already uses every core.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_eval.data import BDG2Paths, load_metadata
from baseline_eval.experiment import (
    METHODS,
    SCORE_YEAR,
    Context,
    DailySeries,
    Method,
    SkipBuildingError,
    evaluate_building,
    threshold_for_budget,
)
from baseline_eval.towt import Hourly, TowtRefit, TowtStatic, hour_of_week
from baseline_eval.run_main import (
    _BUDGET_GRID,
    _CALENDAR,
    _DEFAULT_MIN_COMPLETENESS,
    _DEFAULT_MIN_SQM,
    _DEFAULT_OUT_DIR,
    _build_series,
    _candidates,
    _daily_weather,
)
from baseline_eval.baseline import WARNING_Z
from baseline_eval.baseline import compute_quality

ALL_METHODS = (*METHODS, "towt_static", "towt_refit")
COMPARISONS = (
    ("towt_static", "static"),
    ("towt_refit", "towt_static"),
    ("towt_refit", "rolling_refit"),
    ("towt_refit", "seasonal_naive"),
)
_RESAMPLES = 2000
_HOURS = pd.date_range(_CALENDAR[0], periods=len(_CALENDAR) * 24, freq="h")


def _hourly_temperature(paths: BDG2Paths) -> dict[str, np.ndarray]:
    raw = pd.read_csv(
        paths.weather, usecols=["timestamp", "site_id", "airTemperature"], parse_dates=["timestamp"]
    ).dropna(subset=["airTemperature"])
    out = {}
    for site, group in raw.groupby("site_id"):
        hourly = group.groupby("timestamp")["airTemperature"].mean().reindex(_HOURS)
        filled = hourly.interpolate(limit_direction="both").to_numpy(dtype=float)
        out[str(site)] = (filled * 9.0 / 5.0 + 32.0).reshape(-1, 24)
    return out


def _evaluate(job: tuple[DailySeries, np.ndarray, np.ndarray, int, int]) -> dict[str, object]:
    series, load, temp_f, reps, seed = job
    hourly = Hourly(load=load, temp_f=temp_f, hour_of_week=hour_of_week(series.days))
    towt: dict[str, float] = {}

    def extra(ctx: Context) -> list[Method]:
        static = TowtStatic(hourly, ctx)
        scored = np.flatnonzero(ctx.scored)
        quality = compute_quality(series.y[scored], static.fit.pred[scored])
        fit_days = np.flatnonzero(ctx.valid[: ctx.score_start])
        in_sample = compute_quality(series.y[fit_days], static.fit.pred[fit_days])
        towt.update(
            towt_cv_2016=in_sample.cv_rmse, towt_nmbe_2016=in_sample.nmbe,
            towt_cv_2017=quality.cv_rmse, towt_nmbe_2017=quality.nmbe,
        )
        return [static, TowtRefit(hourly, static.fit)]

    try:
        r = evaluate_building(series, reps=reps, seed=seed, extra_methods=extra)
    except SkipBuildingError as err:
        return {"building_id": series.building_id, "skipped": str(err)}

    row: dict[str, object] = {"building_id": series.building_id, **r.fit, **towt}
    for m in ALL_METHODS:
        z = np.abs(r.clean_z[m])
        z = z[np.isfinite(z)]
        peaks = np.array(
            [np.nanmax(np.append(np.sign(e.magnitude) * e.z, -np.inf)) for e in r.events if e.method == m]
        )
        row[f"{m}|days"], row[f"{m}|alerts"] = z.size, int((z >= WARNING_Z).sum())
        row[f"{m}|updates"], row[f"{m}|events"] = r.n_updates[m], peaks.size
        row[f"{m}|hit_z"] = int((peaks >= WARNING_Z).sum())
        for b in _BUDGET_GRID:
            # As in run_main: without scores there is no threshold, so nothing is detected.
            threshold = threshold_for_budget(z, b) if z.size else float("nan")
            row[f"{m}|hit_{b}"] = int((peaks >= threshold).sum())
    return row


def _report(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, str]:
    n = len(df)
    rng = np.random.default_rng(seed)
    weights = np.stack(
        [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(_RESAMPLES)]
    ).astype(float)
    metrics = {"alert_rate": ("alerts", "days"), "detect_z2.5": ("hit_z", "events")}
    metrics |= {f"detect_{b:.1%}": (f"hit_{b}", "events") for b in _BUDGET_GRID}
    rows, boot = [], {}

    def add(metric: str, method: str, est: float, samples: np.ndarray) -> None:
        lo, hi = np.percentile(samples, [2.5, 97.5])
        rows.append({"metric": metric, "method": method, "pct": 100 * est, "lo": 100 * lo, "hi": 100 * hi})

    for metric, (num, den) in metrics.items():
        for m in ALL_METHODS:
            a, b = df[f"{m}|{num}"].to_numpy(float), df[f"{m}|{den}"].to_numpy(float)
            boot[metric, m] = (a.sum() / b.sum(), (weights @ a) / (weights @ b))
            add(metric, m, *boot[metric, m])
        for a, b in COMPARISONS:
            add(metric, f"{a} - {b}", boot[metric, a][0] - boot[metric, b][0],
                boot[metric, a][1] - boot[metric, b][1])

    passes = {}
    for label, prefix in (("static", ""), ("towt_static", "towt_")):
        for year in (2016, 2017):
            cv = df[f"{prefix}cv_{year}" if prefix else f"cv_rmse_{year}"]
            nmbe = df[f"{prefix}nmbe_{year}"]
            ok = ((cv <= 0.20) & (nmbe.abs() <= 0.05)).to_numpy(float)
            passes[label, year] = (ok.mean(), (weights @ ok) / n)
            add(f"within_bounds_{year}", label, *passes[label, year])
    for year in (2016, 2017):
        a, b = passes["towt_static", year], passes["static", year]
        add(f"within_bounds_{year}", "towt_static - static", a[0] - b[0], a[1] - b[1])

    table = pd.DataFrame(rows)
    lines = [f"# TOWT evaluation: {n} buildings", ""]
    for metric in table["metric"].unique():
        lines += [f"**{metric}** (%, 95% CI)", "", "| | estimate | interval |", "|---|---|---|"]
        for r in table[table["metric"] == metric].itertuples():
            lines.append(f"| {r.method} | {r.pct:.1f} | {r.lo:.1f} to {r.hi:.1f} |")
        lines.append("")
    med = df[["cv_rmse_2016", "cv_rmse_2017", "towt_cv_2016", "towt_cv_2017"]].median()
    lines.append("Median daily CV(RMSE): " + ", ".join(f"{k} {v:.3f}" for k, v in med.items()))
    better = (df["towt_cv_2017"] < df["cv_rmse_2017"]).mean()
    lines.append(f"TOWT has the lower {SCORE_YEAR} CV(RMSE) in {better:.1%} of buildings.")
    return table, "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bdg2-root", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR.parent / "towt")
    parser.add_argument("--max-buildings", type=int, default=0)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    started = time.monotonic()
    paths = BDG2Paths.from_root(args.bdg2_root)
    paths.assert_exist()
    candidates = _candidates(load_metadata(paths), min_sqm=_DEFAULT_MIN_SQM, types=None)
    header = set(pd.read_csv(paths.electricity, nrows=0).columns)
    ids = [b for b in candidates["building_id"] if b in header]
    raw = pd.read_csv(
        paths.electricity, usecols=["timestamp", *ids], parse_dates=["timestamp"], index_col="timestamp"
    )
    daily = raw.resample("D").sum(min_count=24).reindex(_CALENDAR)
    raw = raw.reindex(_HOURS)
    selected, info, _ = _build_series(
        candidates, daily, _daily_weather(paths), min_completeness=_DEFAULT_MIN_COMPLETENESS
    )
    temps = _hourly_temperature(paths)
    jobs = [
        (s, raw[s.building_id].to_numpy(float).reshape(-1, 24), temps[str(i["site_id"])], args.reps, args.seed)
        for s, i in zip(selected, info, strict=True)
    ]
    del raw, daily
    if args.max_buildings:
        keep = np.random.default_rng(args.seed).choice(len(jobs), args.max_buildings, replace=False)
        jobs = [jobs[i] for i in np.sort(keep)]
    print(f"loaded {len(jobs)} buildings in {time.monotonic() - started:.0f} s", flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(_evaluate, jobs), start=1):
            results.append(row)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({time.monotonic() - started:.0f} s)", flush=True)

    skipped = [r for r in results if "skipped" in r]
    df = pd.DataFrame([r for r in results if "skipped" not in r])
    table, summary = _report(df, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "per_building.csv", index=False)
    table.round(3).to_csv(args.out_dir / "results.csv", index=False)
    (args.out_dir / "summary.md").write_text(summary, encoding="utf-8")
    (args.out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "finished_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
                "seed": args.seed, "reps": args.reps, "n_buildings": len(df), "skipped": skipped,
                "resamples": _RESAMPLES,
                "no_scores": {
                    m: df.loc[df[f"{m}|days"] == 0, "building_id"].tolist() for m in ALL_METHODS
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
