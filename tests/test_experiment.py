"""Unit tests for the BDG2 out-of-sample experiment (pure logic, no BDG2 files)."""
from datetime import date

import numpy as np
import pytest

from baseline_eval.experiment import (
    DURATIONS,
    MAGNITUDES,
    METHODS,
    RUNNERS,
    DailySeries,
    SeasonalNaive,
    SkipBuildingError,
    evaluate_building,
    event_starts,
    first_crossing,
    inject,
    prepare,
    signed_max,
    threshold_for_budget,
    window_mean,
)
from synth_building import generate_synthetic_energy


def _series(*, shift_2017: float = 0.0, add_2017: float = 0.0, seed: int = 3) -> DailySeries:
    """Two years of synthetic daily energy starting 2016-01-01 (a leap year).

    2017 (from index 366) is scaled by ``1 + shift_2017``, then raised by ``add_2017``.
    """
    df = generate_synthetic_energy(
        start=date(2016, 1, 1), days=731, alpha=100.0, noise_sigma=2.0, seed=seed
    )
    y = df["value"].to_numpy(dtype=float, copy=True)
    y[366:] = y[366:] * (1.0 + shift_2017) + add_2017
    return DailySeries(
        building_id="synthetic",
        days=np.array(df["day"].tolist(), dtype="datetime64[D]"),
        y=y,
        hdd65=df["hdd65"].to_numpy(dtype=float),
        cdd65=df["cdd65"].to_numpy(dtype=float),
    )


def test_inject_scales_only_the_window() -> None:
    y = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    out = inject(y, 1, 3, 0.5)
    np.testing.assert_allclose(out, [1.0, 3.0, np.nan, 6.0, 5.0])
    np.testing.assert_allclose(y, [1.0, 2.0, np.nan, 4.0, 5.0])


def test_window_mean_uses_only_masked_days() -> None:
    y = np.array([10.0, 20.0, 30.0, 40.0])
    mask = np.array([True, False, True, True])
    assert window_mean(y, mask, 3, lookback=2) == pytest.approx(35.0)
    assert np.isnan(window_mean(y, np.zeros(4, dtype=bool), 3, lookback=2))


def test_prepare_locates_the_scoring_year() -> None:
    ctx = prepare(_series())
    assert ctx.score_start == 366
    assert int(ctx.scored.sum()) == 365
    assert ctx.static.cv_rmse < 0.05


def test_prepare_skips_a_building_without_fit_year_data() -> None:
    series = _series()
    y = series.y.copy()
    y[:366] = np.nan
    with pytest.raises(SkipBuildingError):
        prepare(
            DailySeries(
                building_id="empty-2016",
                days=series.days,
                y=y,
                hdd65=series.hdd65,
                cdd65=series.cdd65,
            )
        )


@pytest.mark.parametrize("method", METHODS)
def test_zero_magnitude_event_reproduces_clean_scores(method: str) -> None:
    # A level shift in 2017 makes the refitting and recalibrating methods
    # update mid-year, so the resume-from-state paths are exercised.
    ctx = prepare(_series(shift_2017=0.3))
    runner = RUNNERS[method]
    clean = runner.run_clean(ctx)
    for offset in (3, 40, 200):
        start = ctx.score_start + offset
        end = start + 13
        z = runner.score_event(ctx, clean, ctx.series.y.copy(), start, end)
        np.testing.assert_allclose(z, clean.z[start : end + 1], rtol=1e-9, atol=1e-9)


def test_static_flags_a_large_spike_on_its_first_day() -> None:
    ctx = prepare(_series())
    runner = RUNNERS["static"]
    clean = runner.run_clean(ctx)
    start, end = ctx.score_start + 150, ctx.score_start + 152
    z = runner.score_event(ctx, clean, inject(ctx.series.y, start, end, 0.5), start, end)
    assert first_crossing(z, 4.0) == 0


def test_validity_test_relevels_after_a_level_shift() -> None:
    # A step of 40 kWh/day (about 28% of mean use) that re-leveling removes exactly.
    ctx = prepare(_series(add_2017=40.0))
    static = RUNNERS["static"].run_clean(ctx)
    recal = RUNNERS["drift_recal"].run_clean(ctx)

    def warning_rate(z: np.ndarray) -> float:
        return float(np.mean(np.abs(z[ctx.scored]) >= 2.5))

    assert warning_rate(static.z) > 0.9
    assert warning_rate(recal.z) < 0.25
    assert recal.n_updates >= 1


def test_seasonal_naive_predicts_the_same_weekday_median() -> None:
    y = np.arange(40, dtype=float)
    has_y = np.ones(40, dtype=bool)
    assert SeasonalNaive.predict(y, has_y, 35) == pytest.approx(17.5)  # median of 28, 21, 14, 7
    has_y[[28, 21, 14]] = False
    assert np.isnan(SeasonalNaive.predict(y, has_y, 35))


def test_event_starts_keep_whole_windows_in_the_scoring_year() -> None:
    scored = np.array([False, False, True, True, True, False, True, True])
    np.testing.assert_array_equal(event_starts(scored, 2, score_start=2), [2, 3, 6])
    np.testing.assert_array_equal(event_starts(scored, 3, score_start=3), [])


def test_threshold_and_crossing_helpers() -> None:
    abs_z = np.arange(1, 101, dtype=float)
    threshold = threshold_for_budget(abs_z, 0.05)
    assert np.mean(abs_z >= threshold) == pytest.approx(0.05)

    z = np.array([0.5, np.nan, 3.0, 5.0])
    assert first_crossing(z, 2.5) == 2
    assert first_crossing(z, 6.0) == -1
    assert signed_max(z, magnitude=-0.2) == pytest.approx(-0.5)
    assert np.isnan(signed_max(np.array([np.nan]), magnitude=0.1))


def test_evaluate_building_covers_every_scenario_and_method() -> None:
    result = evaluate_building(_series(), reps=1, seed=11)
    assert set(result.clean_z) == set(METHODS)
    assert all(z.size == 365 for z in result.clean_z.values())
    assert result.baseline_invalid.size == 365
    assert len(result.events) == len(METHODS) * len(MAGNITUDES) * len(DURATIONS)
    assert result.fit["cv_rmse_2016"] < 0.05

    # Same seed, same anomalies.
    again = evaluate_building(_series(), reps=1, seed=11)
    assert [e.start for e in again.events] == [e.start for e in result.events]
