# Test plan: a stronger baseline (written 2026-12-26, before any result was seen)

**Question.** Do the paper's three findings survive if its regression (degree days + weekend + month) is replaced with the Time-of-Week-and-Temperature (TOWT) model, one of the ten models in Granderson et al. 2016?

**Two methods are added; the four existing ones are unchanged.**

- `towt_static`: TOWT fitted on 2016, never updated.
- `towt_refit`: TOWT refitted every 7 days on the trailing 365 days, like `rolling_refit`.

**Model.** Hourly load = one level per hour of the week (168) + a piecewise-linear temperature response with six equal-width segments over the training temperature range, fitted separately for occupied and unoccupied hours of the week. An hour of the week counts as occupied when at least 65% of its residuals from a simple regression on degrees below 50 F and above 65 F are positive. Hourly predictions are summed to daily totals. Missing hourly temperatures are interpolated in time. There is no tuning: one specification, one run.

**Everything else is the same:** the 656 buildings, scored days, injected anomalies (seed 2026), z-score rule (using TOWT's own daily CV(RMSE) from its training window), alert budgets, and building-level bootstrap. Check: the four existing methods must reproduce the published numbers.

**How results will be read (95% intervals on paired differences):**

1. *Baselines degrade.* Holds if the share of buildings within CV(RMSE) <= 0.20 and |NMBE| <= 0.05 still falls clearly from 2016 to 2017 with TOWT.
2. *Updating cuts alerts.* Holds if `towt_refit` alerts on fewer unperturbed days than `towt_static` and does not detect fewer anomalies at |z| >= 2.5.
3. *Weather adds no detection power.* Compare `towt_refit` with `seasonal_naive` at 1% and 5% budgets. If TOWT detects more at both, finding 3 is wrong as written and must be withdrawn or limited to the simple regression. If neither differs or the weekday median detects more, the finding holds for both regressions. If the budgets disagree, report exactly that.

All results are reported whichever way they come out.
