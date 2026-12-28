# BDG2 out-of-sample evaluation

Run 2026-12-26 22:56 UTC: seed 2026, 3 injected anomalies per scenario and building.

## Data

- Buildings evaluated: 656 of 661 selected (16 sites).
- Candidates dropped before selection: {'energy+weather coverage below 90%': 468}.
- Buildings that failed evaluation: 5 (e.g. ('Eagle_assembly_Noel', 'skipped: non-positive or constant consumption in the fit year')).
- Primary uses: Education 306, Office 128, Lodging/residential 83, Entertainment/public assembly 46, Public services 39, Parking 15, Healthcare 12, Services 9, Other 4, Manufacturing/industrial 4, Warehouse/storage 4, Technology/science 2, Food sales and service 2, Retail 2.

## Static baseline: fit year vs scoring year

| Period | CV(RMSE), median (IQR) | NMBE, median (IQR) | Within the screening bounds (CV <= 0.20, |NMBE| <= 0.05) |
|---|---|---|---|
| 2016 (in-sample) | 0.100 (0.068-0.150) | 0.000 (0.000-0.000) | 82.3% |
| 2017 (out of sample) | 0.169 (0.107-0.324) | -0.010 (-0.070-0.042) | 41.8% |

- Buildings with |NMBE 2017| > 0.10: 36.3%.
- Scored 2017 days on which the static baseline fails the 30-day validity test (|NMBE| > 0.10): 39.3%; those days carry 75.9% of the static detector's warnings.

## Alerts on the unperturbed 2017 data (default thresholds)

BDG2's cleaned meter data have outliers removed but may still hold real, unlabeled anomalies, so these rates are upper bounds on the false-positive rate.

| Method | Warning rate (|z| >= 2.5) | Critical rate (|z| >= 4.0) | Median building warning rate | Updates per building |
|---|---|---|---|---|
| static | 22.8% | 11.4% | 14.1% | 0.0 |
| rolling_refit | 14.0% | 5.8% | 8.0% | 53.0 |
| drift_recal | 14.5% | 6.5% | 9.7% | 4.6 |
| seasonal_naive | 4.3% | 0.9% | 3.9% | 0.0 |

## Detection of injected anomalies at the warning threshold (|z| >= 2.5)

Share of injected anomalies with at least one day at or beyond the threshold in the injected direction.

| Method | -50% | -30% | -20% | -10% | +10% | +20% | +30% | +50% |
|---|---|---|---|---|---|---|---|---|
| static | 85.9% | 71.9% | 57.7% | 38.8% | 33.1% | 53.3% | 68.9% | 83.0% |
| rolling_refit | 88.5% | 75.8% | 60.5% | 37.4% | 32.6% | 55.9% | 73.2% | 86.6% |
| drift_recal | 86.9% | 72.9% | 56.7% | 33.8% | 34.5% | 56.3% | 71.4% | 83.5% |
| seasonal_naive | 80.9% | 61.8% | 47.2% | 24.8% | 27.5% | 48.9% | 64.0% | 80.7% |

| Method | 1 d | 3 d | 7 d | 14 d |
|---|---|---|---|---|
| static | 52.0% | 59.0% | 64.9% | 70.5% |
| rolling_refit | 53.3% | 61.0% | 67.9% | 73.1% |
| drift_recal | 51.2% | 59.2% | 65.8% | 71.7% |
| seasonal_naive | 45.3% | 52.6% | 58.2% | 61.8% |

## Detection at a matched alert budget (1.0% of each building's clean days)

Each building's threshold, per method, is set so that it alerts on the same share of its own unperturbed 2017 days, which makes the detection rates comparable.

| Method | Per-building threshold, median (IQR) | Detected, all scenarios | Median delay (days) |
|---|---|---|---|
| static | 4.742 (3.695-6.555) | 35.1% | 0 |
| rolling_refit | 4.500 (3.593-5.980) | 36.8% | 0 |
| drift_recal | 4.549 (3.657-5.720) | 35.6% | 0 |
| seasonal_naive | 3.617 (3.118-4.269) | 36.4% | 0 |

| Method | -50% | -30% | -20% | -10% | +10% | +20% | +30% | +50% |
|---|---|---|---|---|---|---|---|---|
| static | 63.7% | 42.1% | 26.4% | 11.6% | 11.9% | 25.6% | 39.7% | 60.0% |
| rolling_refit | 68.1% | 44.6% | 27.7% | 11.4% | 10.8% | 25.4% | 41.8% | 64.4% |
| drift_recal | 64.9% | 42.1% | 25.7% | 10.4% | 11.6% | 26.0% | 41.6% | 62.5% |
| seasonal_naive | 63.2% | 40.1% | 27.6% | 12.5% | 13.1% | 28.6% | 42.4% | 63.7% |

| Method | 1 d | 3 d | 7 d | 14 d |
|---|---|---|---|---|
| static | 27.9% | 32.8% | 37.2% | 42.7% |
| rolling_refit | 29.7% | 35.0% | 38.8% | 43.7% |
| drift_recal | 28.3% | 33.4% | 37.8% | 42.9% |
| seasonal_naive | 31.4% | 35.2% | 38.5% | 40.4% |

Detection rate, all scenarios, at other per-building alert budgets:

| Method | 0.5% | 1.0% | 2.0% | 5.0% | 10.0% |
|---|---|---|---|---|---|
| static | 31.7% | 35.1% | 40.8% | 49.5% | 56.6% |
| rolling_refit | 32.6% | 36.8% | 43.5% | 54.6% | 63.5% |
| drift_recal | 32.0% | 35.6% | 41.8% | 52.0% | 60.6% |
| seasonal_naive | 30.1% | 36.4% | 44.9% | 57.9% | 68.3% |

## Uncertainty (building-level bootstrap, 2,000 resamples, 95% CI)

- Static baseline within the screening bounds: 82.3% (79.4-85.1) in 2016, 41.8% (38.1-45.4) in 2017.

| Metric | static | rolling_refit | drift_recal | seasonal_naive |
|---|---|---|---|---|
| Warning rate on clean days (|z| >= 2.5) | 22.8% (21.1-24.6) | 14.0% (12.8-15.1) | 14.5% (13.2-15.7) | 4.3% (4.1-4.4) |
| Detection at |z| >= 2.5 | 61.6% (60.0-63.2) | 63.8% (62.3-65.3) | 62.0% (60.2-63.8) | 54.5% (52.7-56.3) |
| Detection at a 1% per-building budget | 35.1% (33.2-37.1) | 36.8% (34.8-38.8) | 35.6% (33.7-37.6) | 36.4% (34.4-38.4) |
| Detection at a 5% per-building budget | 49.5% (47.5-51.6) | 54.6% (52.6-56.7) | 52.0% (49.9-54.2) | 57.9% (56.1-59.8) |

Paired differences (percentage points; an interval that excludes 0 is a real difference):

| Metric | rolling_refit - static | drift_recal - static | seasonal_naive - static | drift_recal - rolling_refit | seasonal_naive - rolling_refit |
|---|---|---|---|---|---|
| Warning rate on clean days (|z| >= 2.5) | -8.8 (-9.7 to -8.0) | -8.3 (-9.5 to -7.1) | -18.5 (-20.3 to -16.8) | +0.5 (-0.2 to +1.3) | -9.7 (-10.8 to -8.6) |
| Detection at |z| >= 2.5 | +2.2 (+1.4 to +3.1) | +0.4 (-0.1 to +0.9) | -7.1 (-8.5 to -5.7) | -1.8 (-2.9 to -0.8) | -9.3 (-10.3 to -8.4) |
| Detection at a 1% per-building budget | +1.7 (+1.1 to +2.2) | +0.5 (-0.2 to +1.1) | +1.3 (-0.2 to +2.7) | -1.2 (-2.0 to -0.4) | -0.4 (-1.8 to +1.0) |
| Detection at a 5% per-building budget | +5.1 (+4.4 to +5.7) | +2.5 (+1.7 to +3.2) | +8.4 (+6.7 to +9.9) | -2.6 (-3.5 to -1.7) | +3.3 (+1.9 to +4.7) |

