"""Main evaluation: four methods on every eligible BDG2 building (Sections 4.1 to 4.3).

Selects every BDG2 building with an electricity meter, at least --min-sqm of
floor area (default 2,323 m^2, the 25,000 ft^2 LL97 threshold), and at least
--min-completeness of days with both energy and weather in 2016 and in 2017.
For each one it fits the baseline on 2016, scores 2017 with the
methods in ``baseline_eval.experiment``, and injects synthetic anomalies
into 2017 to measure detection.

Run::

    python -m baseline_eval.run_main --bdg2-root data --max-buildings 20
    python -m baseline_eval.run_main --bdg2-root data

Outputs (default ``results/main/``):

  - ``buildings.csv``        selected buildings and their data coverage
  - ``fit_quality.csv``      static baseline, 2016 in-sample vs 2017 out of sample
  - ``alert_rates.csv``      alerts per building and method on unperturbed 2017 data
  - ``injections.csv``       one row per injected anomaly and method
  - ``threshold_curve.csv``  pooled alert rate and detection rate per fixed threshold
  - ``building_thresholds.csv``  per-building |z| thresholds at the --alert-budget
  - ``budget_curve.csv``     detection rate per method at per-building alert budgets
  - ``summary.md``           tables for the paper
  - ``run_config.json``      parameters, inputs, and package versions
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_eval.data import BDG2Paths, load_metadata
from baseline_eval.experiment import (
    DURATIONS,
    FIT_YEAR,
    MAGNITUDES,
    METHODS,
    SCORE_YEAR,
    VALIDITY_NMBE_BOUND,
    BuildingResult,
    DailySeries,
    SkipBuildingError,
    evaluate_building,
    first_crossing,
    signed_max,
    threshold_for_budget,
)
from baseline_eval.baseline import CRITICAL_Z, WARNING_Z

_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OUT_DIR = _ROOT / "results" / "main"

_DEFAULT_MIN_SQM = 2323.0  # 25,000 ft^2, the LL97 applicability threshold
_DEFAULT_MIN_COMPLETENESS = 0.90
_MIN_WEATHER_HOURS = 18  # hourly readings needed for a daily mean temperature
_BASE_F = 65.0
# Screening bounds of Section 3.2 (not criteria of ASHRAE Guideline 14).
_BOUND_CV_RMSE = 0.20
_BOUND_NMBE = 0.05
_THRESHOLD_GRID = np.round(np.arange(1.0, 10.001, 0.1), 2)
_BUDGET_GRID = (0.005, 0.01, 0.02, 0.05, 0.10)
_BOOTSTRAP_RESAMPLES = 2000
_CALENDAR = pd.date_range(f"{FIT_YEAR}-01-01", f"{SCORE_YEAR}-12-31", freq="D")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _candidates(meta: pd.DataFrame, *, min_sqm: float, types: list[str] | None) -> pd.DataFrame:
    df = meta
    if "electricity" in df.columns:
        # BDG2 v1.0 stores this as "Yes"/NaN, not an int flag.
        df = df[df["electricity"].astype(str).str.strip().str.lower() == "yes"]
    df = df[df["sqm"].fillna(0) >= min_sqm]
    if types:
        df = df[df["primary_use"].isin(types)]
    return df.sort_values("building_id").reset_index(drop=True)


def _daily_electricity(paths: BDG2Paths, building_ids: list[str]) -> pd.DataFrame:
    """Daily kWh per building; NaN on days without all 24 hourly readings."""
    header = set(pd.read_csv(paths.electricity, nrows=0).columns)
    ids = [b for b in building_ids if b in header]
    hourly = pd.read_csv(
        paths.electricity,
        usecols=["timestamp", *ids],
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    return hourly.resample("D").sum(min_count=24).reindex(_CALENDAR)


def _daily_weather(paths: BDG2Paths) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Daily (HDD65, CDD65) arrays on the study calendar, per site.

    BDG2 weather timestamps are local time, like the meter data, so hours
    group into days without a time-zone shift.
    """
    hourly = pd.read_csv(
        paths.weather,
        usecols=["timestamp", "site_id", "airTemperature"],
        parse_dates=["timestamp"],
    ).dropna(subset=["airTemperature"])
    hourly["day"] = hourly["timestamp"].dt.normalize()
    daily = hourly.groupby(["site_id", "day"])["airTemperature"].agg(["mean", "count"])
    daily = daily[daily["count"] >= _MIN_WEATHER_HOURS]
    temp_f = daily["mean"] * 9.0 / 5.0 + 32.0
    hdd = (_BASE_F - temp_f).clip(lower=0.0)
    cdd = (temp_f - _BASE_F).clip(lower=0.0)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for site in daily.index.get_level_values("site_id").unique():
        out[str(site)] = (
            hdd.xs(site, level="site_id").reindex(_CALENDAR).to_numpy(dtype=float),
            cdd.xs(site, level="site_id").reindex(_CALENDAR).to_numpy(dtype=float),
        )
    return out


def _build_series(
    candidates: pd.DataFrame,
    elec: pd.DataFrame,
    weather: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    min_completeness: float,
) -> tuple[list[DailySeries], list[dict[str, object]], Counter[str]]:
    days = _CALENDAR.to_numpy().astype("datetime64[D]")
    selected: list[DailySeries] = []
    rows: list[dict[str, object]] = []
    skipped: Counter[str] = Counter()
    for rec in candidates.itertuples(index=False):
        building_id, site = str(rec.building_id), str(rec.site_id)
        if building_id not in elec.columns:
            skipped["no electricity column"] += 1
            continue
        if site not in weather:
            skipped["no weather for its site"] += 1
            continue
        hdd, cdd = weather[site]
        series = DailySeries(
            building_id=building_id,
            days=days,
            y=elec[building_id].to_numpy(dtype=float),
            hdd65=hdd,
            cdd65=cdd,
        )
        coverage_fit = float(series.valid[series.year_mask(FIT_YEAR)].mean())
        coverage_score = float(series.valid[series.year_mask(SCORE_YEAR)].mean())
        if min(coverage_fit, coverage_score) < min_completeness:
            skipped[f"energy+weather coverage below {min_completeness:.0%}"] += 1
            continue
        selected.append(series)
        rows.append(
            {
                "building_id": building_id,
                "site_id": site,
                "primary_use": rec.primary_use,
                "sqm": round(float(rec.sqm), 1),
                f"coverage_{FIT_YEAR}": round(coverage_fit, 4),
                f"coverage_{SCORE_YEAR}": round(coverage_score, 4),
            }
        )
    return selected, rows, skipped


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _evaluate_all(
    series_list: list[DailySeries], *, reps: int, seed: int, workers: int
) -> tuple[list[BuildingResult], dict[str, str]]:
    results: list[BuildingResult] = []
    failures: dict[str, str] = {}
    started = time.monotonic()
    total = len(series_list)

    def record(building_id: str, outcome: BuildingResult | BaseException, done: int) -> None:
        if isinstance(outcome, SkipBuildingError):
            failures[building_id] = f"skipped: {outcome}"
        elif isinstance(outcome, BaseException):
            failures[building_id] = f"error: {type(outcome).__name__}: {outcome}"
        else:
            results.append(outcome)
        if done % 25 == 0 or done == total:
            elapsed = time.monotonic() - started
            print(f"  {done}/{total} buildings ({elapsed:,.0f} s)", flush=True)

    if workers <= 1:
        for done, series in enumerate(series_list, start=1):
            try:
                outcome: BuildingResult | BaseException = evaluate_building(
                    series, reps=reps, seed=seed
                )
            except Exception as exc:
                outcome = exc
            record(series.building_id, outcome, done)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(evaluate_building, s, reps=reps, seed=seed): s.building_id
                for s in series_list
            }
            for done, future in enumerate(as_completed(futures), start=1):
                exc = future.exception()
                record(futures[future], exc if exc is not None else future.result(), done)

    results.sort(key=lambda r: r.building_id)
    return results, failures


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _fit_table(results: list[BuildingResult]) -> pd.DataFrame:
    df = pd.DataFrame([{"building_id": r.building_id, **r.fit} for r in results])
    for year in (FIT_YEAR, SCORE_YEAR):
        df[f"within_bounds_{year}"] = (df[f"cv_rmse_{year}"] <= _BOUND_CV_RMSE) & (
            df[f"nmbe_{year}"].abs() <= _BOUND_NMBE
        )
    return df


def _alert_table(results: list[BuildingResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        for method in METHODS:
            abs_z = np.abs(r.clean_z[method])
            warning = abs_z >= WARNING_Z
            row: dict[str, object] = {
                "building_id": r.building_id,
                "method": method,
                "n_scored": int(np.isfinite(abs_z).sum()),
                "n_warning": int(warning.sum()),
                "n_critical": int((abs_z >= CRITICAL_Z).sum()),
                "n_updates": r.n_updates[method],
            }
            if method == "static":
                row["n_invalid_baseline_days"] = int(r.baseline_invalid.sum())
                row["n_warning_on_invalid_days"] = int((warning & r.baseline_invalid).sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    df["warning_rate"] = df["n_warning"] / df["n_scored"]
    df["critical_rate"] = df["n_critical"] / df["n_scored"]
    return df


def _pooled_abs_z(results: list[BuildingResult]) -> dict[str, np.ndarray]:
    pooled = {}
    for method in METHODS:
        values = np.abs(np.concatenate([r.clean_z[method] for r in results]))
        pooled[method] = values[np.isfinite(values)]
    return pooled


def _building_thresholds(results: list[BuildingResult], budget: float) -> pd.DataFrame:
    """Per building and method, the |z| threshold that alerts on `budget` of its clean days.

    Calibrating per building, as an operator tuning each building would, keeps
    a few buildings with extreme residuals from setting everyone's threshold.
    """
    rows = []
    for r in results:
        for method in METHODS:
            abs_z = np.abs(r.clean_z[method])
            abs_z = abs_z[np.isfinite(abs_z)]
            threshold = threshold_for_budget(abs_z, budget) if abs_z.size else float("nan")
            rows.append({"building_id": r.building_id, "method": method, "threshold": threshold})
    return pd.DataFrame(rows)


def _event_table(results: list[BuildingResult], thresholds: pd.DataFrame) -> pd.DataFrame:
    by_key = {
        (b, m): t for b, m, t in thresholds[["building_id", "method", "threshold"]].itertuples(
            index=False
        )
    }
    rows = []
    for r in results:
        for ev in r.events:
            z = ev.z.astype(float)
            signed = np.sign(ev.magnitude) * z
            threshold = by_key[(r.building_id, ev.method)]
            rows.append(
                {
                    "building_id": r.building_id,
                    "method": ev.method,
                    "magnitude": ev.magnitude,
                    "duration": ev.duration,
                    "start": _CALENDAR[ev.start].date().isoformat(),
                    "max_signed_z": signed_max(z, ev.magnitude),
                    "delay_warning": first_crossing(signed, WARNING_Z),
                    "delay_critical": first_crossing(signed, CRITICAL_Z),
                    "threshold_budget": threshold,
                    "delay_budget": first_crossing(signed, threshold),
                }
            )
    return pd.DataFrame(rows)


def _detected_at_budgets(
    events: pd.DataFrame, thresholds: dict[float, pd.DataFrame]
) -> pd.DataFrame:
    """Events with one boolean column per alert budget: detected at that building's threshold."""
    out = events[["building_id", "method", "max_signed_z"]].copy()
    for budget, table in thresholds.items():
        merged = out[["building_id", "method"]].merge(
            table, on=["building_id", "method"], how="left"
        )
        out[f"det_{budget}"] = out["max_signed_z"].to_numpy() >= merged["threshold"].to_numpy()
    return out


def _budget_curve(detected: pd.DataFrame) -> pd.DataFrame:
    """Detection rate per method when every building alerts on a given share of clean days."""
    rows = []
    for budget in _BUDGET_GRID:
        rates = detected.groupby("method")[f"det_{budget}"].mean()
        rows += [
            {"alert_budget": budget, "method": m, "detection_rate": float(r)}
            for m, r in rates.items()
        ]
    return pd.DataFrame(rows)


def _bootstrap(
    *,
    fit: pd.DataFrame,
    alerts: pd.DataFrame,
    detected: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    """95% intervals from resampling buildings (a cluster bootstrap).

    Days and injected anomalies within a building are correlated, so buildings,
    not days or events, are the unit resampled. Differences between methods
    use the same resamples, so they are paired.
    """
    ids = fit["building_id"].to_numpy()
    n = ids.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(_BOOTSTRAP_RESAMPLES, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in idx]).astype(float)

    def per_building(df: pd.DataFrame, column: str, how: str) -> dict[str, np.ndarray]:
        table = df.groupby(["method", "building_id"])[column].agg(how).unstack("building_id")
        table = table.reindex(columns=ids).fillna(0.0)
        return {m: table.loc[m].to_numpy(dtype=float) for m in METHODS}

    scored = per_building(alerts, "n_scored", "sum")
    warned = per_building(alerts, "n_warning", "sum")
    n_events = per_building(detected, "max_signed_z", "size")

    estimates: dict[tuple[str, str], tuple[float, np.ndarray]] = {}

    def ratio(metric: str, num: dict[str, np.ndarray], den: dict[str, np.ndarray]) -> None:
        for m in METHODS:
            estimates[(metric, m)] = (
                num[m].sum() / den[m].sum(),
                (weights @ num[m]) / (weights @ den[m]),
            )

    ratio("warning_rate_clean", warned, scored)
    hits = detected.assign(det_warning=detected["max_signed_z"] >= WARNING_Z)
    ratio("detection_at_warning", per_building(hits, "det_warning", "sum"), n_events)
    for budget in _BUDGET_GRID:
        ratio(
            f"detection_at_budget_{budget}",
            per_building(detected, f"det_{budget}", "sum"),
            n_events,
        )

    rows = []
    for year in (FIT_YEAR, SCORE_YEAR):
        within = fit[f"within_bounds_{year}"].to_numpy(dtype=float)
        cv = fit[f"cv_rmse_{year}"].to_numpy(dtype=float)
        for metric, est, boot in (
            (f"share_within_bounds_{year}", within.mean(), (weights @ within) / n),
            (f"median_cv_rmse_{year}", float(np.median(cv)), np.median(cv[idx], axis=1)),
        ):
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append({"metric": metric, "method": "static", "estimate": est, "lo": lo, "hi": hi})

    for (metric, method), (est, boot) in estimates.items():
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rows.append({"metric": metric, "method": method, "estimate": est, "lo": lo, "hi": hi})

    pairs = [(m, "static") for m in METHODS if m != "static"]
    pairs += [("drift_recal", "rolling_refit"), ("seasonal_naive", "rolling_refit")]
    metrics = {metric for metric, _ in estimates}
    for metric in sorted(metrics):
        for a, b in pairs:
            est = estimates[(metric, a)][0] - estimates[(metric, b)][0]
            boot = estimates[(metric, a)][1] - estimates[(metric, b)][1]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(
                {"metric": metric, "method": f"{a} - {b}", "estimate": est, "lo": lo, "hi": hi}
            )
    return pd.DataFrame(rows)


def _threshold_curve(pooled: dict[str, np.ndarray], events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        maxima = events.loc[events["method"] == method, "max_signed_z"].to_numpy(dtype=float)
        for threshold in _THRESHOLD_GRID:
            rows.append(
                {
                    "method": method,
                    "threshold": float(threshold),
                    "alert_rate": float(np.mean(pooled[method] >= threshold)),
                    "detection_rate": float(np.mean(maxima >= threshold)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%" if np.isfinite(x) else "n/a"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _median_iqr(values: pd.Series) -> str:
    q1, med, q3 = values.quantile([0.25, 0.5, 0.75])
    return f"{med:.3f} ({q1:.3f}-{q3:.3f})"


def _detection_table(events: pd.DataFrame, detected: pd.Series, column: str) -> str:
    """Markdown table of detection rates, one row per method, one column per value."""
    table = detected.groupby([events["method"], events[column]]).mean().unstack(column)
    if column == "magnitude":
        headers = [f"{v:+.0%}" for v in table.columns]
    else:
        headers = [f"{v} d" for v in table.columns]
    rows = [[method, *(_pct(table.loc[method, v]) for v in table.columns)] for method in METHODS]
    return _md_table(["Method", *headers], rows)


def _summary(
    *,
    buildings: pd.DataFrame,
    skipped: Counter[str],
    failures: dict[str, str],
    fit: pd.DataFrame,
    alerts: pd.DataFrame,
    events: pd.DataFrame,
    thresholds: pd.DataFrame,
    budgets: pd.DataFrame,
    ci: pd.DataFrame,
    budget: float,
    config: dict[str, object],
) -> str:
    out = [
        "# BDG2 out-of-sample evaluation",
        "",
        f"Run {config['finished_utc']}: seed {config['seed']}, {config['reps']} injected "
        "anomalies per scenario and building.",
        "",
        "## Data",
        "",
        f"- Buildings evaluated: {len(fit)} of {len(buildings)} selected "
        f"({buildings['site_id'].nunique()} sites).",
        f"- Candidates dropped before selection: {dict(skipped) or 'none'}.",
        f"- Buildings that failed evaluation: {len(failures)}"
        + (f" (e.g. {next(iter(failures.items()))})" if failures else "")
        + ".",
        "- Primary uses: "
        + ", ".join(
            f"{use} {n}"
            for use, n in buildings.loc[
                buildings["building_id"].isin(fit["building_id"]), "primary_use"
            ]
            .value_counts()
            .items()
        )
        + ".",
        "",
        "## Static baseline: fit year vs scoring year",
        "",
        _md_table(
            [
                "Period",
                "CV(RMSE), median (IQR)",
                "NMBE, median (IQR)",
                "Within the screening bounds (CV <= 0.20, |NMBE| <= 0.05)",
            ],
            [
                [
                    f"{year} ({label})",
                    _median_iqr(fit[f"cv_rmse_{year}"]),
                    _median_iqr(fit[f"nmbe_{year}"]),
                    _pct(fit[f"within_bounds_{year}"].mean()),
                ]
                for year, label in ((FIT_YEAR, "in-sample"), (SCORE_YEAR, "out of sample"))
            ],
        ),
        "",
        f"- Buildings with |NMBE {SCORE_YEAR}| > 0.10: "
        f"{_pct((fit[f'nmbe_{SCORE_YEAR}'].abs() > 0.10).mean())}.",
    ]

    static = alerts[alerts["method"] == "static"]
    invalid_share = static["n_invalid_baseline_days"].sum() / static["n_scored"].sum()
    warnings_on_invalid = static["n_warning_on_invalid_days"].sum() / max(
        static["n_warning"].sum(), 1
    )
    out += [
        f"- Scored {SCORE_YEAR} days on which the static baseline fails the 30-day validity "
        f"test (|NMBE| > {VALIDITY_NMBE_BOUND:.2f}): {_pct(invalid_share)}; those days carry "
        f"{_pct(warnings_on_invalid)} of the static detector's warnings.",
        "",
        f"## Alerts on the unperturbed {SCORE_YEAR} data (default thresholds)",
        "",
        "BDG2's cleaned meter data have outliers removed but may still hold real, unlabeled "
        "anomalies, so these rates are upper bounds on the false-positive rate.",
        "",
    ]
    alert_rows = []
    for method in METHODS:
        m = alerts[alerts["method"] == method]
        alert_rows.append(
            [
                method,
                _pct(m["n_warning"].sum() / m["n_scored"].sum()),
                _pct(m["n_critical"].sum() / m["n_scored"].sum()),
                _pct(m["warning_rate"].median()),
                f"{m['n_updates'].mean():.1f}",
            ]
        )
    out += [
        _md_table(
            [
                "Method",
                f"Warning rate (|z| >= {WARNING_Z})",
                f"Critical rate (|z| >= {CRITICAL_Z})",
                "Median building warning rate",
                "Updates per building",
            ],
            alert_rows,
        ),
        "",
    ]

    at_warning = events["max_signed_z"] >= WARNING_Z
    out += [
        f"## Detection of injected anomalies at the warning threshold (|z| >= {WARNING_Z})",
        "",
        "Share of injected anomalies with at least one day at or beyond the threshold in the "
        "injected direction.",
        "",
        _detection_table(events, at_warning, "magnitude"),
        "",
        _detection_table(events, at_warning, "duration"),
        "",
    ]

    at_budget = events["max_signed_z"] >= events["threshold_budget"]
    delay_rows = []
    for method in METHODS:
        sel = events["method"] == method
        hits = events[sel & (events["delay_budget"] >= 0)]
        delay_rows.append(
            [
                method,
                _median_iqr(thresholds.loc[thresholds["method"] == method, "threshold"]),
                _pct(at_budget[sel].mean()),
                f"{hits['delay_budget'].median():.0f}" if len(hits) else "n/a",
            ]
        )
    curve = budgets.pivot(index="method", columns="alert_budget", values="detection_rate")
    out += [
        f"## Detection at a matched alert budget ({budget:.1%} of each building's clean days)",
        "",
        "Each building's threshold, per method, is set so that it alerts on the same share of "
        f"its own unperturbed {SCORE_YEAR} days, which makes the detection rates comparable.",
        "",
        _md_table(
            [
                "Method",
                "Per-building threshold, median (IQR)",
                "Detected, all scenarios",
                "Median delay (days)",
            ],
            delay_rows,
        ),
        "",
        _detection_table(events, at_budget, "magnitude"),
        "",
        _detection_table(events, at_budget, "duration"),
        "",
        "Detection rate, all scenarios, at other per-building alert budgets:",
        "",
        _md_table(
            ["Method", *(f"{b:.1%}" for b in curve.columns)],
            [[m, *(_pct(curve.loc[m, b]) for b in curve.columns)] for m in METHODS],
        ),
        "",
    ]

    def interval(metric: str, method: str, *, points: bool = False) -> str:
        row = ci[(ci["metric"] == metric) & (ci["method"] == method)].iloc[0]
        est, lo, hi = (100.0 * float(row[k]) for k in ("estimate", "lo", "hi"))
        if points:
            return f"{est:+.1f} ({lo:+.1f} to {hi:+.1f})"
        return f"{est:.1f}% ({lo:.1f}-{hi:.1f})"

    key_metrics = [
        ("warning_rate_clean", f"Warning rate on clean days (|z| >= {WARNING_Z})"),
        ("detection_at_warning", f"Detection at |z| >= {WARNING_Z}"),
        ("detection_at_budget_0.01", "Detection at a 1% per-building budget"),
        ("detection_at_budget_0.05", "Detection at a 5% per-building budget"),
    ]
    comparisons = [
        "rolling_refit - static",
        "drift_recal - static",
        "seasonal_naive - static",
        "drift_recal - rolling_refit",
        "seasonal_naive - rolling_refit",
    ]
    out += [
        f"## Uncertainty (building-level bootstrap, {_BOOTSTRAP_RESAMPLES:,} resamples, 95% CI)",
        "",
        "- Static baseline within the screening bounds: "
        f"{interval(f'share_within_bounds_{FIT_YEAR}', 'static')} in {FIT_YEAR}, "
        f"{interval(f'share_within_bounds_{SCORE_YEAR}', 'static')} in {SCORE_YEAR}.",
        "",
        _md_table(
            ["Metric", *METHODS],
            [[label, *(interval(metric, m) for m in METHODS)] for metric, label in key_metrics],
        ),
        "",
        "Paired differences (percentage points; an interval that excludes 0 is a real difference):",
        "",
        _md_table(
            ["Metric", *comparisons],
            [
                [label, *(interval(metric, c, points=True) for c in comparisons)]
                for metric, label in key_metrics
            ],
        ),
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bdg2-root", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--min-sqm", type=float, default=_DEFAULT_MIN_SQM)
    parser.add_argument("--min-completeness", type=float, default=_DEFAULT_MIN_COMPLETENESS)
    parser.add_argument("--types", nargs="*", default=None, help="primary_use values to keep")
    parser.add_argument(
        "--max-buildings", type=int, default=0, help="random sample for a quick run (0 = all)"
    )
    parser.add_argument("--reps", type=int, default=3, help="anomalies per scenario and building")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument(
        "--alert-budget", type=float, default=0.01, help="share of days for matched thresholds"
    )
    args = parser.parse_args()

    paths = BDG2Paths.from_root(args.bdg2_root)
    paths.assert_exist()

    print("Loading BDG2 metadata, electricity, and weather...", flush=True)
    candidates = _candidates(load_metadata(paths), min_sqm=args.min_sqm, types=args.types)
    elec = _daily_electricity(paths, candidates["building_id"].tolist())
    weather = _daily_weather(paths)
    series_list, building_rows, skipped = _build_series(
        candidates, elec, weather, min_completeness=args.min_completeness
    )
    del elec
    if args.max_buildings and args.max_buildings < len(series_list):
        rng = np.random.default_rng(args.seed)
        keep = np.sort(rng.choice(len(series_list), size=args.max_buildings, replace=False))
        series_list = [series_list[i] for i in keep]
        building_rows = [building_rows[i] for i in keep]
    if not series_list:
        print("No BDG2 building passed the selection filters.", file=sys.stderr)
        return 2
    print(
        f"{len(candidates)} candidates, {len(series_list)} selected; "
        f"evaluating with {args.workers} worker(s)...",
        flush=True,
    )

    results, failures = _evaluate_all(
        series_list, reps=args.reps, seed=args.seed, workers=args.workers
    )
    if not results:
        print(f"Every building failed: {failures}", file=sys.stderr)
        return 3

    buildings = pd.DataFrame(building_rows)
    fit = _fit_table(results)
    alerts = _alert_table(results)
    pooled = _pooled_abs_z(results)
    by_budget = {b: _building_thresholds(results, b) for b in {*_BUDGET_GRID, args.alert_budget}}
    thresholds = by_budget[args.alert_budget]
    events = _event_table(results, thresholds)
    curve = _threshold_curve(pooled, events)
    detected = _detected_at_budgets(events, by_budget)
    budgets = _budget_curve(detected)
    ci = _bootstrap(fit=fit, alerts=alerts, detected=detected, seed=args.seed)

    config: dict[str, object] = {
        "finished_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "seed": args.seed,
        "reps": args.reps,
        "min_sqm": args.min_sqm,
        "min_completeness": args.min_completeness,
        "types": args.types,
        "max_buildings": args.max_buildings,
        "alert_budget": args.alert_budget,
        "median_building_thresholds": thresholds.groupby("method")["threshold"].median().to_dict(),
        "methods": list(METHODS),
        "magnitudes": list(MAGNITUDES),
        "durations": list(DURATIONS),
        "n_candidates": len(candidates),
        "n_selected": len(series_list),
        "n_evaluated": len(results),
        "failures": failures,
        "versions": {pkg: version(pkg) for pkg in ("numpy", "pandas", "statsmodels")},
    }

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    buildings.to_csv(out_dir / "buildings.csv", index=False)
    fit.round(4).to_csv(out_dir / "fit_quality.csv", index=False)
    alerts.round(4).to_csv(out_dir / "alert_rates.csv", index=False)
    events.round(3).to_csv(out_dir / "injections.csv", index=False)
    curve.round(4).to_csv(out_dir / "threshold_curve.csv", index=False)
    budgets.round(4).to_csv(out_dir / "budget_curve.csv", index=False)
    ci.round(4).to_csv(out_dir / "bootstrap_ci.csv", index=False)
    thresholds.round(3).to_csv(out_dir / "building_thresholds.csv", index=False)
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary = _summary(
        buildings=buildings,
        skipped=skipped,
        failures=failures,
        fit=fit,
        alerts=alerts,
        events=events,
        thresholds=thresholds,
        budgets=budgets,
        ci=ci,
        budget=args.alert_budget,
        config=config,
    )
    (out_dir / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print()
    print(summary)
    print(f"\nOutputs written under {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
