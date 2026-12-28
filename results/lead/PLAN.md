# Test plan: real labeled anomalies from LEAD1.0 (written 2026-12-26, before any result was seen)

**Question.** Do the methods compare the same way on anomalies that people labeled as they do on the injected ones?

**Data.** The public "small" LEAD1.0 release (200 meters, hourly, 2016) joined to BDG2 through BDG2's competition building numbers. Known before writing this plan: 107 meters match the paper's 656 buildings, with 2,516 days holding at least one labeled hour. A building is dropped if the median ratio of LEAD to BDG2 readings in 2016 is outside 0.98-1.02.

**Reversed years.** LEAD covers only 2016, the paper's fitting year. Regressions are therefore fitted on 2017 (BDG2 cleaned) and score 2016 (LEAD's own readings, because BDG2's cleaning removed some labeled hours). This measures detection with a baseline from the adjacent year. It is not how a live system would run.

**Methods.** Daily regression (static), the same with validity test + re-leveling, TOWT (static), and the same-weekday median. Weekly refitting is left out: it would need earlier data than 2016.

**Days.** Only days with 24 readings and weather. The first 84 days of 2016 are warm-up for every method, so the median never uses 2017 data. All methods are compared on the same days.

**Measures.**
- *Primary:* share of labeled days detected at a 1% and a 5% alert budget. A day is labeled if any of its hours is. Each building's threshold is the matching quantile of |z| on its own unlabeled days.
- *Secondary:* the same for days with at least 6 labeled hours; the mean over buildings, so that a few buildings with many labels do not decide the result; and detection and alert rate at |z| >= 2.5.
- 95% intervals from 2,000 resamples of buildings; differences are paired.

**How results will be read.**
1. If both regressions detect more labeled days than the median at 1% and 5% (intervals exclude 0), finding 3 ("weather adds little detection power") is contradicted by real labels and must be changed.
2. If the median does as well or better, that is consistent with finding 3 but is weak support: annotators looked for breaks in daily and weekly patterns, which is close to what the median measures.
3. Anything mixed is reported as mixed.

One specification, one run. The result goes in the paper whichever way it comes out.
