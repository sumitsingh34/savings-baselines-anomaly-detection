"""Time-of-Week-and-Temperature (TOWT) baseline for the BDG2 experiment.

Hourly load is modeled as one level per hour of the week plus a
piecewise-linear response to outdoor temperature, fitted separately for
occupied and unoccupied hours of the week (Mathieu et al. 2011; one of the
models tested in Granderson et al. 2016). Hourly predictions are summed to
daily totals, so the methods here are scored exactly like the daily ones in
``baseline_eval.experiment``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from baseline_eval.experiment import (
    MIN_TRAIN_DAYS,
    REFIT_EVERY_DAYS,
    TRAIN_WINDOW_DAYS,
    CleanRun,
    Context,
    SkipBuildingError,
    window_mean,
    zscore,
)

N_SEGMENTS = 6
OCCUPIED_SHARE = 0.65
_HOURS_PER_WEEK = 168


@dataclass(frozen=True, slots=True)
class Hourly:
    """One building's hourly data, one row per calendar day."""

    load: np.ndarray  # (days, 24); NaN where missing
    temp_f: np.ndarray  # (days, 24); gaps already interpolated
    hour_of_week: np.ndarray  # (days, 24), 0 = Monday 00:00


@dataclass(frozen=True, slots=True)
class TowtFit:
    pred: np.ndarray  # daily totals for every day; NaN without temperature
    cv_rmse: float  # daily, over the training days


def hour_of_week(days: np.ndarray) -> np.ndarray:
    # 1970-01-01 was a Thursday (weekday 3).
    weekday = (days.astype("datetime64[D]").astype(int) + 3) % 7
    return weekday[:, None] * 24 + np.arange(24)[None, :]


def temperature_segments(temp: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Split temperature into additive segments; the end segments are open.

    The columns sum to ``temp - knots[0]``, so a fitted slope per column gives
    a continuous piecewise-linear response that extends beyond the knots.
    """
    columns = []
    last = knots.size - 2
    for i in range(last + 1):
        lo, hi = knots[i], knots[i + 1]
        piece = temp - lo
        if i > 0:
            piece = np.maximum(piece, 0.0)
        if i < last:
            piece = np.minimum(piece, hi - lo)
        columns.append(piece)
    return np.stack(columns, axis=-1)


def _occupied_hours(load: np.ndarray, temp: np.ndarray, how: np.ndarray) -> np.ndarray:
    """Which hours of the week usually run above a simple temperature model."""
    x = np.column_stack(
        [np.ones(load.size), np.maximum(50.0 - temp, 0.0), np.maximum(temp - 65.0, 0.0)]
    )
    beta = np.linalg.lstsq(x, load, rcond=None)[0]
    above = (load - x @ beta) > 0
    count = np.bincount(how, minlength=_HOURS_PER_WEEK)
    return np.bincount(how, weights=above, minlength=_HOURS_PER_WEEK) >= OCCUPIED_SHARE * count


def fit_towt(hourly: Hourly, load: np.ndarray, train_days: np.ndarray) -> TowtFit | None:
    """Fit on the given day indices; None if there are too few."""
    if train_days.size < MIN_TRAIN_DAYS:
        return None
    y = load[train_days].ravel()
    temp = hourly.temp_f[train_days].ravel()
    how = hourly.hour_of_week[train_days].ravel()

    occupied = _occupied_hours(y, temp, how)
    knots = np.linspace(temp.min(), temp.max(), N_SEGMENTS + 1)

    def temperature_columns(t: np.ndarray, h: np.ndarray) -> np.ndarray:
        segments = temperature_segments(t, knots)
        occ = occupied[h][:, None]
        return np.concatenate([segments * occ, segments * ~occ], axis=1)

    # Removing each hour-of-week mean from both sides gives the same slopes as
    # including 168 indicator columns, at a fraction of the cost.
    x = temperature_columns(temp, how)
    count = np.maximum(np.bincount(how, minlength=_HOURS_PER_WEEK), 1)
    y_mean = np.bincount(how, weights=y, minlength=_HOURS_PER_WEEK) / count
    x_mean = np.stack(
        [np.bincount(how, weights=c, minlength=_HOURS_PER_WEEK) / count for c in x.T], axis=1
    )
    slopes = np.linalg.lstsq(x - x_mean[how], y - y_mean[how], rcond=None)[0]
    level = y_mean - x_mean @ slopes

    all_how = hourly.hour_of_week.ravel()
    fitted = level[all_how] + temperature_columns(hourly.temp_f.ravel(), all_how) @ slopes
    pred = fitted.reshape(-1, 24).sum(axis=1)

    actual = load[train_days].sum(axis=1)
    if actual.mean() <= 0:
        return None
    rmse = float(np.sqrt(np.mean((actual - pred[train_days]) ** 2)))
    return TowtFit(pred=pred, cv_rmse=rmse / float(actual.mean()))


def _score(ctx: Context, y: np.ndarray, t: int, fit: TowtFit) -> float:
    return zscore(y[t], fit.pred[t], fit.cv_rmse, window_mean(y, ctx.valid, t))


class TowtStatic:
    """TOWT fitted on the fit year, never updated."""

    name: ClassVar[str] = "towt_static"

    def __init__(self, hourly: Hourly, ctx: Context) -> None:
        fit = fit_towt(hourly, hourly.load, np.flatnonzero(ctx.valid[: ctx.score_start]))
        if fit is None:
            raise SkipBuildingError("TOWT could not be fitted on the fit year")
        self.fit = fit

    def run_clean(self, ctx: Context) -> CleanRun:
        z = np.full(ctx.n, np.nan)
        for t in np.flatnonzero(ctx.scored):
            z[t] = _score(ctx, ctx.series.y, int(t), self.fit)
        return CleanRun(z=z)

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        return np.array(
            [_score(ctx, y, t, self.fit) if ctx.scored[t] else np.nan for t in range(start, end + 1)]
        )


class TowtRefit:
    """TOWT refitted on the trailing 365 days every REFIT_EVERY_DAYS days."""

    name: ClassVar[str] = "towt_refit"

    def __init__(self, hourly: Hourly, first: TowtFit) -> None:
        self.hourly = hourly
        self.first = first

    def run_clean(self, ctx: Context) -> CleanRun:
        z = np.full(ctx.n, np.nan)
        active: list[TowtFit | None] = [None] * ctx.n
        current, n_updates = self.first, 0
        for t in range(ctx.score_start, ctx.n):
            if (t - ctx.score_start) % REFIT_EVERY_DAYS == 0:
                refit = self._refit(ctx, self.hourly.load, t)
                if refit is not None:
                    current, n_updates = refit, n_updates + 1
            active[t] = current
            if ctx.scored[t]:
                z[t] = _score(ctx, ctx.series.y, t, current)
        return CleanRun(z=z, n_updates=n_updates, state=active)

    def score_event(
        self, ctx: Context, clean: CleanRun, y: np.ndarray, start: int, end: int
    ) -> np.ndarray:
        # The model active on `start` was fitted on days before the anomaly.
        current: TowtFit = clean.state[start]  # type: ignore[index]
        load = None
        out = []
        for t in range(start, end + 1):
            if t > start and (t - ctx.score_start) % REFIT_EVERY_DAYS == 0:
                if load is None:
                    load = _perturbed_load(self.hourly.load, ctx.series.y, y, start, end)
                refit = self._refit(ctx, load, t)
                if refit is not None:
                    current = refit
            out.append(_score(ctx, y, t, current) if ctx.scored[t] else np.nan)
        return np.array(out)

    def _refit(self, ctx: Context, load: np.ndarray, t: int) -> TowtFit | None:
        lo = max(t - TRAIN_WINDOW_DAYS, 0)
        return fit_towt(self.hourly, load, np.flatnonzero(ctx.valid[lo:t]) + lo)


def _perturbed_load(
    load: np.ndarray, y_clean: np.ndarray, y: np.ndarray, start: int, end: int
) -> np.ndarray:
    """Hourly load on which the days of an injected anomaly are scaled like the daily total."""
    out = load.copy()
    for d in range(start, end + 1):
        if y_clean[d] != 0:
            out[d] *= y[d] / y_clean[d]
    return out
