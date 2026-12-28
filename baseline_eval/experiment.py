"""Methods, injected anomalies, and scoring for one building.

Pure logic behind ``baseline_eval.run_main``. For one building's daily
series it fits the baseline regression on 2016, scores every
2017 day online with four methods, and injects synthetic anomalies into 2017
to measure detection. Nothing here does I/O, so the functions are unit-testable
and safe to run in worker processes.

Every method standardizes residuals the same way::

    z_t = (y_t - y_hat_t) / (cv * mean(y over the lookback window ending at t))

Methods:

- ``static``: the 2016 fit, never updated (the implemented detector).
- ``rolling_refit``: refit on the trailing 365 days every 7 days.
- ``drift_recal``: the 2016 fit plus a baseline-validity test. When the
  trailing 30-day NMBE exceeds a bound, the baseline's level is re-estimated:
  predictions are shifted by the trailing 30-day mean residual. (A
  multiplicative ratio is ill-conditioned: OLS baselines can predict values
  near or below zero, which made the ratio explode on real buildings.)
- ``seasonal_naive``: median of the same weekday over the previous four
  weeks, without a weather model.
"""
from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import ClassVar, Protocol

import numpy as np
import pandas as pd

from baseline_eval.baseline import compute_quality, fit_option_c, predict_from_coefficients

FIT_YEAR = 2016
SCORE_YEAR = 2017

# The detector scores day t against the mean of [t - 30, t].
LOOKBACK_DAYS = 30

TRAIN_WINDOW_DAYS = 365
MIN_TRAIN_DAYS = 300
REFIT_EVERY_DAYS = 7

# Baseline-validity test: NMBE of the trailing 30 days against the baseline.
VALIDITY_WINDOW_DAYS = 30
VALIDITY_MIN_DAYS = 20
VALIDITY_NMBE_BOUND = 0.10
RECAL_COOLDOWN_DAYS = 30

NAIVE_WEEKS = 4
NAIVE_MIN_VALUES = 2
NAIVE_SCALE_WINDOW_DAYS = 56
NAIVE_SCALE_MIN_DAYS = 20

METHODS = ("static", "rolling_refit", "drift_recal", "seasonal_naive")
MAGNITUDES = (-0.5, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.5)
DURATIONS = (1, 3, 7, 14)


class SkipBuildingError(Exception):
    """The building cannot be evaluated (the message says why)."""


@dataclass(frozen=True, slots=True)
class DailySeries:
    """One building's contiguous daily series over the fit and scoring years.

    ``y`` is NaN on days without a complete meter reading; ``hdd65`` and
    ``cdd65`` are NaN on days without weather.
    """

    building_id: str
    days: np.ndarray  # datetime64[D], one entry per calendar day
    y: np.ndarray
    hdd65: np.ndarray
    cdd65: np.ndarray

    @property
    def valid(self) -> np.ndarray:
        return ~np.isnan(self.y) & ~np.isnan(self.hdd65) & ~np.isnan(self.cdd65)

    def year_mask(self, year: int) -> np.ndarray:
        return self.days.astype("datetime64[Y]").astype(int) + 1970 == year


@dataclass(frozen=True, slots=True)
class Baseline:
    """A fitted Option C regression and its prediction for every day."""

    pred: np.ndarray
    cv_rmse: float
    r_squared: float
    nmbe: float
    n_observations: int


@dataclass(frozen=True, slots=True)
class Context:
    """Per-building arrays shared by all methods."""

    series: DailySeries
    features: pd.DataFrame  # hdd65, cdd65, is_weekend, month for every day
    valid: np.ndarray  # energy and weather present
    has_y: np.ndarray  # energy present
    scored: np.ndarray  # valid days of the scoring year
    score_start: int  # index of January 1 of the scoring year
    static: Baseline

    @property
    def n(self) -> int:
        return int(self.series.y.size)


@dataclass(slots=True)
class CleanRun:
    """Scores of one method on the unperturbed series."""

    z: np.ndarray  # one entry per day; NaN on unscored days
    n_updates: int = 0  # refits or recalibrations during the scoring year
    state: object = None  # what score_event needs to resume mid-year


@dataclass(frozen=True, slots=True)
class EventRecord:
    """Scores of one method over one injected anomaly."""

    method: str
    magnitude: float
    duration: int
    start: int  # series index of the first anomalous day
    z: np.ndarray  # one entry per anomalous day


@dataclass(slots=True)
class BuildingResult:
    building_id: str
    fit: dict[str, float]
    clean_z: dict[str, np.ndarray]  # z on the scored days, per method
    n_updates: dict[str, int]
    baseline_invalid: np.ndarray  # per scored day: static baseline fails the validity test
    events: list[EventRecord] = field(default_factory=list)


class Method(Protocol):
    name: ClassVar[str]

    def run_clean(self, ctx: Context) -> CleanRun: ...

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def features_for(series: DailySeries) -> pd.DataFrame:
    """Regression features for every day."""
    days = pd.DatetimeIndex(series.days)
    return pd.DataFrame(
        {
            "hdd65": series.hdd65,
            "cdd65": series.cdd65,
            "is_weekend": (days.dayofweek >= 5).astype(int),
            "month": days.month.astype(int),
        }
    )


def fit_baseline(
    features: pd.DataFrame,
    valid: np.ndarray,
    y: np.ndarray,
    lo: int,
    hi: int,
    *,
    min_days: int = MIN_TRAIN_DAYS,
) -> Baseline | None:
    """Fit the baseline on valid days in [lo, hi]; None if too few."""
    lo = max(lo, 0)
    idx = np.flatnonzero(valid[lo : hi + 1]) + lo
    if idx.size < min_days:
        return None
    frame = features.iloc[idx].copy()
    frame["value"] = y[idx]
    fit = fit_option_c(frame)
    pred = predict_from_coefficients(
        coefficients=fit.coefficients, feature_names=fit.feature_names, df=features
    )
    return Baseline(
        pred=pred,
        cv_rmse=float(fit.cv_rmse),
        r_squared=float(fit.r_squared),
        nmbe=float(fit.nmbe),
        n_observations=fit.n_observations,
    )


def window_mean(y: np.ndarray, mask: np.ndarray, t: int, lookback: int = LOOKBACK_DAYS) -> float:
    """Mean of y over masked days in [t - lookback, t]; NaN if there are none."""
    lo = max(t - lookback, 0)
    vals = y[lo : t + 1][mask[lo : t + 1]]
    return float(vals.mean()) if vals.size else float("nan")


def zscore(actual: float, predicted: float, cv_rmse: float, level: float) -> float:
    """Standardized residual; NaN when the scale is undefined."""
    scale = cv_rmse * level
    if not (np.isfinite(predicted) and np.isfinite(scale) and scale > 0):
        return float("nan")
    return float((actual - predicted) / scale)


def _window_sums(
    y: np.ndarray, pred: np.ndarray, mask: np.ndarray, lo: int, hi: int, min_days: int
) -> tuple[float, float] | None:
    """(sum of y, sum of pred) over masked days in [lo, hi] with a prediction."""
    lo = max(lo, 0)
    m = mask[lo : hi + 1] & np.isfinite(pred[lo : hi + 1])
    if int(m.sum()) < min_days:
        return None
    return float(y[lo : hi + 1][m].sum()), float(pred[lo : hi + 1][m].sum())


def window_nmbe(
    y: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    lo: int,
    hi: int,
    *,
    min_days: int = VALIDITY_MIN_DAYS,
) -> float | None:
    """NMBE = sum(y - pred) / sum(y) over masked days in [lo, hi]."""
    sums = _window_sums(y, pred, mask, lo, hi, min_days)
    if sums is None or sums[0] <= 0:
        return None
    return (sums[0] - sums[1]) / sums[0]


def inject(y: np.ndarray, start: int, end: int, magnitude: float) -> np.ndarray:
    """Copy of y with days [start, end] scaled by (1 + magnitude)."""
    out = y.copy()
    out[start : end + 1] *= 1.0 + magnitude
    return out


def signed_max(z: np.ndarray, magnitude: float) -> float:
    """Largest z in the direction of the injected anomaly; NaN if none scored."""
    signed = np.sign(magnitude) * z
    vals = signed[np.isfinite(signed)]
    return float(vals.max()) if vals.size else float("nan")


def first_crossing(signed_z: np.ndarray, threshold: float) -> int:
    """Index of the first day with signed z >= threshold, or -1."""
    hits = np.flatnonzero(signed_z >= threshold)
    return int(hits[0]) if hits.size else -1


def threshold_for_budget(abs_z: np.ndarray, budget: float) -> float:
    """Threshold at which a fraction ``budget`` of pooled scores alert."""
    return float(np.quantile(abs_z, 1.0 - budget))


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


class Static:
    """The implemented detector: the 2016 fit, never updated."""

    name: ClassVar[str] = "static"

    def run_clean(self, ctx: Context) -> CleanRun:
        z = np.full(ctx.n, np.nan)
        for t in np.flatnonzero(ctx.scored):
            z[t] = self._score(ctx, ctx.series.y, int(t))
        return CleanRun(z=z)

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        return np.array(
            [self._score(ctx, y, t) if ctx.scored[t] else np.nan for t in range(start, end + 1)]
        )

    @staticmethod
    def _score(ctx: Context, y: np.ndarray, t: int) -> float:
        b = ctx.static
        return zscore(y[t], b.pred[t], b.cv_rmse, window_mean(y, ctx.valid, t))


class RollingRefit:
    """Refit on the trailing 365 days every REFIT_EVERY_DAYS days."""

    name: ClassVar[str] = "rolling_refit"

    def run_clean(self, ctx: Context) -> CleanRun:
        y = ctx.series.y
        z = np.full(ctx.n, np.nan)
        active: list[Baseline | None] = [None] * ctx.n
        current = ctx.static
        n_updates = 0
        for t in range(ctx.score_start, ctx.n):
            if self._is_refit_day(ctx, t):
                refit = self._refit(ctx, y, t)
                if refit is not None:
                    current = refit
                    n_updates += 1
            active[t] = current
            if ctx.scored[t]:
                z[t] = self._score(ctx, y, t, current)
        return CleanRun(z=z, n_updates=n_updates, state=active)

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        # Refits up to and including `start` used only days before the anomaly,
        # so the clean run's model is the right one to resume from.
        active: list[Baseline] = clean.state  # type: ignore[assignment]
        current = active[start]
        out = []
        for t in range(start, end + 1):
            if t > start and self._is_refit_day(ctx, t):
                refit = self._refit(ctx, y, t)
                if refit is not None:
                    current = refit
            out.append(self._score(ctx, y, t, current) if ctx.scored[t] else np.nan)
        return np.array(out)

    @staticmethod
    def _is_refit_day(ctx: Context, t: int) -> bool:
        return (t - ctx.score_start) % REFIT_EVERY_DAYS == 0

    @staticmethod
    def _refit(ctx: Context, y: np.ndarray, t: int) -> Baseline | None:
        return fit_baseline(ctx.features, ctx.valid, y, t - TRAIN_WINDOW_DAYS, t - 1)

    @staticmethod
    def _score(ctx: Context, y: np.ndarray, t: int, b: Baseline) -> float:
        return zscore(y[t], b.pred[t], b.cv_rmse, window_mean(y, ctx.valid, t))


class DriftRecal:
    """The 2016 fit, re-leveled when the baseline-validity test fails."""

    name: ClassVar[str] = "drift_recal"

    def run_clean(self, ctx: Context) -> CleanRun:
        y = ctx.series.y
        z = np.full(ctx.n, np.nan)
        state: list[tuple[float, int] | None] = [None] * ctx.n
        offset, last = 0.0, ctx.score_start
        n_updates = 0
        for t in range(ctx.score_start, ctx.n):
            offset, updated_at = self._check(ctx, y, t, offset, last)
            if updated_at != last:
                n_updates += 1
                last = updated_at
            state[t] = (offset, last)
            if ctx.scored[t]:
                z[t] = self._score(ctx, y, t, offset)
        return CleanRun(z=z, n_updates=n_updates, state=state)

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        # The check made on `start` looked only at days before the anomaly,
        # so the clean run's state after that check is the right one.
        states: list[tuple[float, int]] = clean.state  # type: ignore[assignment]
        offset, last = states[start]
        out = [self._score(ctx, y, start, offset) if ctx.scored[start] else np.nan]
        for t in range(start + 1, end + 1):
            offset, last = self._check(ctx, y, t, offset, last)
            out.append(self._score(ctx, y, t, offset) if ctx.scored[t] else np.nan)
        return np.array(out)

    @staticmethod
    def _check(
        ctx: Context, y: np.ndarray, t: int, offset: float, last: int
    ) -> tuple[float, int]:
        """Validity test made before scoring day t; returns (offset, last update)."""
        if t - last < RECAL_COOLDOWN_DAYS:
            return offset, last
        base = ctx.static.pred
        lo, hi = t - VALIDITY_WINDOW_DAYS, t - 1
        nmbe = window_nmbe(y, base + offset, ctx.valid, lo, hi)
        if nmbe is None or abs(nmbe) <= VALIDITY_NMBE_BOUND:
            return offset, last
        lo = max(lo, 0)
        m = ctx.valid[lo : hi + 1] & np.isfinite(base[lo : hi + 1])
        residuals = y[lo : hi + 1][m] - base[lo : hi + 1][m]
        return float(residuals.mean()), t

    @staticmethod
    def _score(ctx: Context, y: np.ndarray, t: int, offset: float) -> float:
        b = ctx.static
        return zscore(y[t], b.pred[t] + offset, b.cv_rmse, window_mean(y, ctx.valid, t))


class SeasonalNaive:
    """Median of the same weekday over the previous NAIVE_WEEKS weeks."""

    name: ClassVar[str] = "seasonal_naive"

    def run_clean(self, ctx: Context) -> CleanRun:
        y = ctx.series.y
        pred = np.array([self.predict(y, ctx.has_y, t) for t in range(ctx.n)])
        res = y - pred
        has_res = ctx.has_y & np.isfinite(pred)
        z = np.full(ctx.n, np.nan)
        for t in np.flatnonzero(ctx.scored):
            z[t] = self._score(ctx, y, pred, res, has_res, int(t))
        return CleanRun(z=z, state=(pred, res, has_res))

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        # Predictions and residuals before `start` do not depend on the anomaly.
        pred0, res0, has0 = clean.state  # type: ignore[misc]
        pred, res, has_res = pred0.copy(), res0.copy(), has0.copy()
        for d in range(start, end + 1):
            pred[d] = self.predict(y, ctx.has_y, d)
            res[d] = y[d] - pred[d]
            has_res[d] = bool(ctx.has_y[d]) and bool(np.isfinite(pred[d]))
        return np.array(
            [
                self._score(ctx, y, pred, res, has_res, t) if ctx.scored[t] else np.nan
                for t in range(start, end + 1)
            ]
        )

    @staticmethod
    def predict(y: np.ndarray, has_y: np.ndarray, t: int) -> float:
        lags = [t - 7 * k for k in range(1, NAIVE_WEEKS + 1)]
        vals = [y[d] for d in lags if d >= 0 and has_y[d]]
        return float(np.median(vals)) if len(vals) >= NAIVE_MIN_VALUES else float("nan")

    @staticmethod
    def _score(
        ctx: Context,
        y: np.ndarray,
        pred: np.ndarray,
        res: np.ndarray,
        has_res: np.ndarray,
        t: int,
    ) -> float:
        # Relative error of the naive forecast over the trailing window, used
        # in place of the regression's CV(RMSE).
        lo = max(t - NAIVE_SCALE_WINDOW_DAYS, 0)
        m = has_res[lo:t]
        if int(m.sum()) < NAIVE_SCALE_MIN_DAYS:
            return float("nan")
        mean_y = float(y[lo:t][m].mean())
        if mean_y <= 0:
            return float("nan")
        cv = float(np.sqrt(np.mean(res[lo:t][m] ** 2))) / mean_y
        return zscore(y[t], pred[t], cv, window_mean(y, ctx.valid, t))


RUNNERS: dict[str, Method] = {
    runner.name: runner for runner in (Static(), RollingRefit(), DriftRecal(), SeasonalNaive())
}


# ---------------------------------------------------------------------------
# Per-building evaluation
# ---------------------------------------------------------------------------


def prepare(series: DailySeries) -> Context:
    """Fit the static baseline on the fit year; raise SkipBuildingError if impossible."""
    fit_days = np.flatnonzero(series.year_mask(FIT_YEAR))
    score_days = np.flatnonzero(series.year_mask(SCORE_YEAR))
    if fit_days.size == 0 or score_days.size == 0:
        raise SkipBuildingError("series does not cover both years")
    valid = series.valid
    fit_y = series.y[fit_days][valid[fit_days]]
    if fit_y.size and (fit_y.mean() <= 0 or fit_y.std() == 0):
        raise SkipBuildingError("non-positive or constant consumption in the fit year")
    features = features_for(series)
    static = fit_baseline(features, valid, series.y, int(fit_days[0]), int(fit_days[-1]))
    if static is None:
        raise SkipBuildingError(f"fewer than {MIN_TRAIN_DAYS} valid days in {FIT_YEAR}")
    return Context(
        series=series,
        features=features,
        valid=valid,
        has_y=~np.isnan(series.y),
        scored=valid & series.year_mask(SCORE_YEAR),
        score_start=int(score_days[0]),
        static=static,
    )


def event_starts(scored: np.ndarray, duration: int, score_start: int) -> np.ndarray:
    """Start indices whose whole window lies on scored days of the scoring year."""
    window_sums = np.convolve(scored.astype(int), np.ones(duration, dtype=int), mode="valid")
    starts = np.flatnonzero(window_sums == duration)
    return starts[starts >= score_start]


def evaluate_building(
    series: DailySeries,
    *,
    reps: int,
    seed: int,
    extra_methods: Callable[[Context], list[Method]] | None = None,
) -> BuildingResult:
    """Score 2017 with every method and inject `reps` anomalies per scenario.

    `extra_methods` adds methods for one building; all methods see the same anomalies.
    """
    ctx = prepare(series)
    runners = dict(RUNNERS)
    if extra_methods is not None:
        runners.update({m.name: m for m in extra_methods(ctx)})
    y = series.y
    scored_idx = np.flatnonzero(ctx.scored)

    oos = compute_quality(y[scored_idx], ctx.static.pred[scored_idx])
    fit = {
        "n_fit_days": float(ctx.static.n_observations),
        "r_squared_2016": ctx.static.r_squared,
        "cv_rmse_2016": ctx.static.cv_rmse,
        "nmbe_2016": ctx.static.nmbe,
        "n_score_days": float(scored_idx.size),
        "cv_rmse_2017": float(oos.cv_rmse),
        "nmbe_2017": float(oos.nmbe),
    }

    invalid = np.zeros(scored_idx.size, dtype=bool)
    for i, t in enumerate(scored_idx):
        nmbe = window_nmbe(
            y, ctx.static.pred, ctx.valid, int(t) - VALIDITY_WINDOW_DAYS, int(t) - 1
        )
        invalid[i] = nmbe is not None and abs(nmbe) > VALIDITY_NMBE_BOUND

    clean = {name: runner.run_clean(ctx) for name, runner in runners.items()}
    result = BuildingResult(
        building_id=series.building_id,
        fit=fit,
        clean_z={name: run.z[scored_idx] for name, run in clean.items()},
        n_updates={name: run.n_updates for name, run in clean.items()},
        baseline_invalid=invalid,
    )

    # crc32, not hash(): Python salts string hashes per process.
    rng = np.random.default_rng([seed, zlib.crc32(series.building_id.encode())])
    for magnitude in MAGNITUDES:
        for duration in DURATIONS:
            starts = event_starts(ctx.scored, duration, ctx.score_start)
            if starts.size == 0:
                continue
            for _ in range(reps):
                start = int(rng.choice(starts))
                end = start + duration - 1
                perturbed = inject(y, start, end, magnitude)
                for name, runner in runners.items():
                    z = runner.score_event(ctx, clean[name], perturbed, start, end)
                    result.events.append(
                        EventRecord(
                            method=name,
                            magnitude=magnitude,
                            duration=duration,
                            start=start,
                            z=z.astype(np.float32),
                        )
                    )
    return result
