# Savings baselines as daily energy anomaly detectors: evaluation code

Code and results for the paper *Savings Baselines as Daily Energy Anomaly Detectors: Aging, Updating, and a Weather-Free Alternative in 656 Buildings* by Sumit Kumar Singh.

A daily weather regression is fitted to each building's 2016 electricity use and scores every day of 2017. The code compares leaving it alone, refitting it weekly, re-leveling it when a validity test fails, and replacing it with a same-weekday median that ignores weather. It repeats the comparison with an hourly time-of-week-and-temperature model, and checks the methods on anomalies labeled by people.

## Data (not included)

| Data | Where | Files to put in `data/` |
|---|---|---|
| Building Data Genome 2, v1.0 | https://doi.org/10.5281/zenodo.3887306 | `metadata.csv`, `weather.csv`, `electricity_cleaned.csv` |
| LEAD1.0, small release (only for `run_lead`) | https://github.com/samy101/lead-dataset | `lead1.0-small.csv`, unzipped |

## Run

Python 3.12.

```
pip install -r requirements.txt
python -m pytest
python -m baseline_eval.run_main --bdg2-root data
python -m baseline_eval.run_towt --bdg2-root data
python -m baseline_eval.run_lead --bdg2-root data --lead-csv data/lead1.0-small.csv
python -m baseline_eval.posthoc_releveling
python make_figures.py
```

Add `--max-buildings 20` to `run_main` or `run_towt` for a quick try; use another `--out-dir` so that it does not overwrite the full results. `run_lead` reads the list of buildings that `run_main` writes. All random choices use seed 2026.

## Where the paper's numbers come from

| Paper | File |
|---|---|
| Section 4.1, Figure 1 | `results/main/fit_quality.csv`, `summary.md` |
| Table 1, Figure 2, Sections 4.2 and 4.3 | `results/main/bootstrap_ci.csv`, `summary.md` |
| Table 2, Section 4.4 | `results/towt/results.csv` |
| Table 3, Section 4.5 | `results/lead/results.csv`; the unplanned comparison comes from `posthoc_releveling` |

The two `PLAN.md` files were written before the results of those tests were seen. They use the names and section wording of an earlier draft.

Method names in the code: `static` (never updated), `rolling_refit` (weekly refit), `drift_recal` (validity test and re-level), `seasonal_naive` (same-weekday median), `towt_static`, and `towt_refit`.

## Not included

- `results/main/injections.csv`: large, and written again by `run_main`.
- `results/lead/per_building.csv`: derived from LEAD1.0, whose repository states no license. `run_lead` writes it again.
- The software system that the detector belongs to. Only its baseline regression (`baseline_eval/baseline.py`) and default thresholds are here.

## Credit

The files in `results/` are derived from Building Data Genome 2 (Miller et al., CC BY 4.0). Generative AI was used in writing this code; the paper's declaration describes how.

## License

The code is under the MIT License (see `LICENSE`). Building Data Genome 2 and LEAD1.0 keep their own terms.
