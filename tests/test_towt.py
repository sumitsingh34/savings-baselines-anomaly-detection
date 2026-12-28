"""TOWT baseline: recovers a known building, and resumes correctly mid-year."""
import numpy as np
import pytest

from baseline_eval.experiment import DailySeries, evaluate_building, inject, prepare
from baseline_eval.towt import (
    Hourly,
    TowtRefit,
    TowtStatic,
    fit_towt,
    hour_of_week,
    temperature_segments,
)


def _building(*, noise: float = 0.0, shift_2017: float = 0.0) -> tuple[DailySeries, Hourly]:
    """Office with a weekday 8-18 schedule whose cooling and heating run only when occupied."""
    days = np.arange("2016-01-01", "2018-01-01", dtype="datetime64[D]")
    how = hour_of_week(days)
    rng = np.random.default_rng(5)
    doy = np.arange(days.size)[:, None]
    hour = np.arange(24)[None, :]
    weather = np.repeat(rng.normal(0, 6, days.size)[:, None], 24, axis=1)
    temp = 55 - 25 * np.cos(2 * np.pi * doy / 365.25) - 8 * np.cos(2 * np.pi * hour / 24) + weather
    occupied = (how < 120) & (how % 24 >= 8) & (how % 24 < 18)
    load = np.where(occupied, 60 + 1.5 * np.maximum(temp - 65, 0) + 0.8 * np.maximum(50 - temp, 0), 20.0)
    load = load * (1 + noise * rng.standard_normal(load.shape))
    load[366:] *= 1 + shift_2017
    mean_t = temp.mean(axis=1)
    series = DailySeries(
        building_id="towt-test",
        days=days,
        y=load.sum(axis=1),
        hdd65=np.maximum(65 - mean_t, 0),
        cdd65=np.maximum(mean_t - 65, 0),
    )
    return series, Hourly(load=load, temp_f=temp, hour_of_week=how)


def test_hour_of_week_starts_on_monday() -> None:
    days = np.array(["2016-01-04", "2016-01-10"], dtype="datetime64[D]")  # Monday, Sunday
    how = hour_of_week(days)
    assert how[0, 0] == 0
    assert how[1, 23] == 167


def test_segments_add_up_to_temperature_inside_and_outside_the_knots() -> None:
    knots = np.linspace(10, 70, 7)
    temp = np.array([-5.0, 10.0, 33.0, 70.0, 95.0])
    np.testing.assert_allclose(temperature_segments(temp, knots).sum(axis=1), temp - 10)


def test_slopes_match_a_regression_with_all_168_indicators() -> None:
    _, hourly = _building(noise=0.05)
    train = np.arange(366)
    fit = fit_towt(hourly, hourly.load, train)
    y, temp, how = (a[train].ravel() for a in (hourly.load, hourly.temp_f, hourly.hour_of_week))
    knots = np.linspace(temp.min(), temp.max(), 7)
    occ = ((how < 120) & (how % 24 >= 8) & (how % 24 < 18))[:, None]
    seg = temperature_segments(temp, knots)
    x = np.concatenate([np.eye(168)[how], seg * occ, seg * ~occ], axis=1)
    full = (x @ np.linalg.lstsq(x, y, rcond=None)[0]).reshape(-1, 24).sum(axis=1)
    np.testing.assert_allclose(fit.pred[train], full, rtol=1e-6)


def test_beats_the_daily_regression_on_a_scheduled_building() -> None:
    series, hourly = _building(noise=0.05)
    ctx = prepare(series)
    towt = TowtStatic(hourly, ctx).fit
    score = np.flatnonzero(ctx.scored)

    def cv(pred: np.ndarray) -> float:
        return float(np.sqrt(np.mean((series.y[score] - pred[score]) ** 2)) / series.y[score].mean())

    assert cv(towt.pred) < 0.03
    assert cv(towt.pred) < cv(ctx.static.pred)


@pytest.mark.parametrize("which", ["static", "refit"])
def test_zero_magnitude_event_reproduces_clean_scores(which: str) -> None:
    series, hourly = _building(noise=0.05, shift_2017=0.3)
    ctx = prepare(series)
    static = TowtStatic(hourly, ctx)
    method = static if which == "static" else TowtRefit(hourly, static.fit)
    clean = method.run_clean(ctx)
    for offset in (3, 40, 200):
        start, end = ctx.score_start + offset, ctx.score_start + offset + 13
        z = method.score_event(ctx, clean, series.y.copy(), start, end)
        np.testing.assert_allclose(z, clean.z[start : end + 1], rtol=1e-7, atol=1e-7)


def test_refits_during_an_anomaly_see_the_anomaly() -> None:
    series, hourly = _building(noise=0.05)
    ctx = prepare(series)
    refit = TowtRefit(hourly, TowtStatic(hourly, ctx).fit)
    clean = refit.run_clean(ctx)
    assert clean.n_updates == 53
    start, end = ctx.score_start + 150, ctx.score_start + 163
    z = refit.score_event(ctx, clean, inject(series.y, start, end, 0.5), start, end)
    assert z[0] > 4
    assert z[-1] < z[0]  # the anomaly has entered the training window


def test_extra_methods_leave_the_original_results_unchanged() -> None:
    series, hourly = _building(noise=0.05)

    def extra(ctx):
        static = TowtStatic(hourly, ctx)
        return [static, TowtRefit(hourly, static.fit)]

    alone = evaluate_building(series, reps=1, seed=11)
    both = evaluate_building(series, reps=1, seed=11, extra_methods=extra)
    for name, z in alone.clean_z.items():
        np.testing.assert_array_equal(z, both.clean_z[name])
    original = [e for e in both.events if not e.method.startswith("towt")]
    assert [(e.method, e.start) for e in original] == [(e.method, e.start) for e in alone.events]
