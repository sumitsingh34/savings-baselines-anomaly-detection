"""Test the methods on anomalies labeled by people (LEAD1.0, small release; Section 4.5).

LEAD labels 2016 only, so the regressions are fitted on 2017 and score 2016.
The design and how results are read were fixed beforehand in
``results/lead/PLAN.md``.

    python -m baseline_eval.run_lead --bdg2-root data --lead-csv data/lead1.0-small.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_eval.data import BDG2Paths
from baseline_eval.experiment import (
    RUNNERS,
    Context,
    DailySeries,
    features_for,
    fit_baseline,
    threshold_for_budget,
)
from baseline_eval.towt import Hourly, TowtStatic, hour_of_week
from baseline_eval.run_main import _CALENDAR, _DEFAULT_OUT_DIR, _daily_weather
from baseline_eval.run_towt import _HOURS, _hourly_temperature
from baseline_eval.baseline import WARNING_Z

METHODS = ("static", "drift_recal", "towt_static", "seasonal_naive")
COMPARISONS = (
    ("static", "seasonal_naive"),
    ("drift_recal", "seasonal_naive"),
    ("towt_static", "seasonal_naive"),
    ("towt_static", "static"),
)
WARMUP_DAYS = 84  # 4 weeks of lags + 8 weeks of residuals for the weekday median
BUDGETS = (0.01, 0.05)
LONG_LABEL_HOURS = 6
RESAMPLES = 2000
N_2016 = 366
# Series order: 2017 first (fit), then 2016 (score).
ORDER = np.r_[np.arange(N_2016, len(_CALENDAR)), np.arange(N_2016)]
SCORE_START = len(_CALENDAR) - N_2016


def score_building(
    load: np.ndarray, temp_f: np.ndarray, hdd: np.ndarray, cdd: np.ndarray, days: np.ndarray
) -> dict[str, np.ndarray] | None:
    """z per 2016 day for every method; arrays are in ORDER (2017, then 2016)."""
    series = DailySeries("lead", days, load.sum(axis=1), hdd, cdd)
    features = features_for(series)
    static = fit_baseline(features, series.valid, series.y, 0, SCORE_START - 1)
    if static is None:
        return None
    scored = series.valid.copy()
    scored[: SCORE_START + WARMUP_DAYS] = False
    ctx = Context(
        series=series, features=features, valid=series.valid, has_y=~np.isnan(series.y),
        scored=scored, score_start=SCORE_START, static=static,
    )
    towt = TowtStatic(Hourly(load=load, temp_f=temp_f, hour_of_week=hour_of_week(days)), ctx)
    runners = {m: towt if m == "towt_static" else RUNNERS[m] for m in METHODS}
    return {m: runner.run_clean(ctx).z[SCORE_START:] for m, runner in runners.items()}


def tally(z: dict[str, np.ndarray], label_hours: np.ndarray) -> dict[str, int]:
    """Counts for one building, on days that every method scored."""
    ok = np.all([np.isfinite(z[m]) for m in METHODS], axis=0)
    normal, labeled, long = (
        ok & (label_hours == 0), ok & (label_hours > 0), ok & (label_hours >= LONG_LABEL_HOURS)
    )
    row = {"normal": int(normal.sum()), "any": int(labeled.sum()), "long": int(long.sum())}
    for m in METHODS:
        a = np.abs(z[m])
        limits = {"z2.5": WARNING_Z}
        if normal.any():
            limits |= {f"{b:.0%}": threshold_for_budget(a[normal], b) for b in BUDGETS}
        for name, limit in limits.items():
            for kind, mask in (("normal", normal), ("any", labeled), ("long", long)):
                row[f"{m}|{name}|{kind}"] = int((a[mask] >= limit).sum())
    return row


def report(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    n = len(df)
    rng = np.random.default_rng(seed)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(RESAMPLES)])
    rows = []

    def add(measure: str, method: str, est: float, boot: np.ndarray) -> None:
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append((measure, method, 100 * est, 100 * lo, 100 * hi))

    for limit in ("1%", "5%", "z2.5"):
        for kind in ("any", "long", "any, building mean", *(["normal"] if limit == "z2.5" else [])):
            base = kind.split(",")[0]
            den = df[base].to_numpy(float)
            est: dict[str, tuple[float, np.ndarray]] = {}
            for m in METHODS:
                num = df[f"{m}|{limit}|{base}"].to_numpy(float)
                if "mean" in kind:
                    has = (den > 0).astype(float)
                    num, d = np.divide(num, den, out=np.zeros(n), where=den > 0), has
                else:
                    d = den
                est[m] = (num.sum() / d.sum(), (w @ num) / (w @ d))
                add(f"{limit} | {kind}", m, *est[m])
            for a, b in COMPARISONS:
                add(f"{limit} | {kind}", f"{a} - {b}", est[a][0] - est[b][0], est[a][1] - est[b][1])
    return pd.DataFrame(rows, columns=["measure", "method", "pct", "lo", "hi"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bdg2-root", required=True, type=Path)
    parser.add_argument("--lead-csv", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR.parent / "lead")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    paths = BDG2Paths.from_root(args.bdg2_root)
    study = set(pd.read_csv(_DEFAULT_OUT_DIR / "fit_quality.csv")["building_id"])
    meta = pd.read_csv(paths.metadata, low_memory=False)
    meta = meta[meta["building_id"].isin(study) & meta["building_id_kaggle"].notna()]
    lead = pd.read_csv(args.lead_csv, parse_dates=["timestamp"])
    meta = meta[meta["building_id_kaggle"].isin(lead["building_id"].unique())]

    ids = meta["building_id"].tolist()
    clean = pd.read_csv(
        paths.electricity, usecols=["timestamp", *ids], parse_dates=["timestamp"], index_col="timestamp"
    ).reindex(_HOURS)
    temps, weather = _hourly_temperature(paths), _daily_weather(paths)
    days = _CALENDAR.to_numpy().astype("datetime64[D]")[ORDER]
    hours_2016 = _HOURS[: N_2016 * 24]

    rows, dropped = [], {}
    for rec in meta.itertuples():
        own = lead[lead["building_id"] == rec.building_id_kaggle].set_index("timestamp")
        own = own.reindex(hours_2016)
        both = (own["meter_reading"] > 0).to_numpy() & (clean[rec.building_id].to_numpy()[: N_2016 * 24] > 0)
        ratio = np.median(
            own["meter_reading"].to_numpy()[both] / clean[rec.building_id].to_numpy()[: N_2016 * 24][both]
        ) if both.any() else np.nan
        if not 0.98 <= ratio <= 1.02:
            dropped[rec.building_id] = f"LEAD/BDG2 ratio {ratio:.3f}"
            continue
        load = clean[rec.building_id].to_numpy(float).copy()
        load[: N_2016 * 24] = own["meter_reading"].to_numpy(float)
        hdd, cdd = weather[str(rec.site_id)]
        z = score_building(
            load.reshape(-1, 24)[ORDER], temps[str(rec.site_id)][ORDER], hdd[ORDER], cdd[ORDER], days
        )
        if z is None:
            dropped[rec.building_id] = "too few 2017 days"
            continue
        labels = own["anomaly"].fillna(0).to_numpy(float).reshape(-1, 24).sum(axis=1)
        rows.append({"building_id": rec.building_id, "primary_use": rec.primaryspaceusage, **tally(z, labels)})

    df = pd.DataFrame(rows)
    table = report(df, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "per_building.csv", index=False)
    table.round(3).to_csv(args.out_dir / "results.csv", index=False)
    info = {
        "finished_utc": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"), "seed": args.seed,
        "buildings": len(df), "dropped": dropped,
        "buildings_with_labeled_days": int((df["any"] > 0).sum()),
        "labeled_days": int(df["any"].sum()), "labeled_days_6h": int(df["long"].sum()),
        "normal_days": int(df["normal"].sum()),
        "most_labeled_days_in_one_building": int(df["any"].max()),
        "uses": df["primary_use"].value_counts().to_dict(),
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=1))
    for measure, group in table.groupby("measure", sort=False):
        print(f"\n[{measure}]")
        for r in group.itertuples():
            print(f"  {r.method:32s} {r.pct:6.1f}  ({r.lo:.1f} to {r.hi:.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
