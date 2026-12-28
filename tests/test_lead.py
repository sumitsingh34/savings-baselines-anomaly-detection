"""LEAD evaluation: year reversal, warm-up, and counting, on made-up buildings."""
import numpy as np
import pytest

from baseline_eval.towt import hour_of_week
from baseline_eval.run_main import _CALENDAR
from baseline_eval.run_lead import (
    METHODS,
    N_2016,
    ORDER,
    SCORE_START,
    WARMUP_DAYS,
    score_building,
    tally,
)


def _inputs(seed: int = 1):
    """Two years in calendar order: a weekday/weekend building with 3% daily noise."""
    days = _CALENDAR.to_numpy().astype("datetime64[D]")
    rng = np.random.default_rng(seed)
    n = days.size
    mean_t = 55 - 25 * np.cos(2 * np.pi * np.arange(n) / 365.25) + rng.normal(0, 5, n)
    temp = np.repeat(mean_t[:, None], 24, axis=1)
    weekday = hour_of_week(days)[:, 0] < 120
    load = np.repeat(np.where(weekday, 50.0, 30.0)[:, None], 24, axis=1) + 0.3 * np.maximum(temp - 65, 0)
    load *= 1 + rng.normal(0, 0.03, n)[:, None]
    return days, load, temp, np.maximum(65 - mean_t, 0), np.maximum(mean_t - 65, 0)


def _score(load, days, temp, hdd, cdd):
    return score_building(load[ORDER], temp[ORDER], hdd[ORDER], cdd[ORDER], days[ORDER])


def test_order_puts_2017_before_2016() -> None:
    days = _CALENDAR.to_numpy().astype("datetime64[D]")[ORDER]
    assert str(days[0]) == "2017-01-01"
    assert str(days[SCORE_START]) == "2016-01-01"
    assert days.size - SCORE_START == N_2016


def test_every_method_flags_a_large_drop_on_the_right_day() -> None:
    days, load, temp, hdd, cdd = _inputs()
    load[200] *= 0.4  # a day in 2016
    z = _score(load, days, temp, hdd, cdd)
    for m in METHODS:
        assert z[m].size == N_2016
        assert np.isnan(z[m][:WARMUP_DAYS]).all()
        assert int(np.nanargmin(z[m])) == 200


def test_the_weekday_median_never_sees_2017() -> None:
    days, load, temp, hdd, cdd = _inputs()
    before = _score(load, days, temp, hdd, cdd)["seasonal_naive"]
    changed = load.copy()
    changed[N_2016:] *= 5
    after = _score(changed, days, temp, hdd, cdd)["seasonal_naive"]
    np.testing.assert_allclose(before, after)


def test_tally_uses_unlabeled_days_for_thresholds_and_common_days_only() -> None:
    n = 200
    z = {m: np.linspace(0.01, 2.0, n) for m in METHODS}
    labels = np.zeros(n)
    labels[[10, 20, 30]] = [1, 6, 24]
    for m in METHODS:
        z[m] = z[m].copy()
        z[m][[20, 30]] = -9.0  # large negative scores count too
    z["static"][30] = np.nan  # one method missing drops the day for all
    row = tally(z, labels)
    assert (row["normal"], row["any"], row["long"]) == (197, 2, 1)
    for m in METHODS:
        assert row[f"{m}|1%|any"] == 1
        assert row[f"{m}|1%|long"] == 1
        assert row[f"{m}|1%|normal"] / row["normal"] == pytest.approx(0.01, abs=0.006)
