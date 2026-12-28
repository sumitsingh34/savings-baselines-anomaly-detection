"""The one comparison that was not planned: re-leveling against the static baseline on LEAD1.0.

    python -m baseline_eval.posthoc_releveling      # after run_lead
"""
from pathlib import Path

import numpy as np
import pandas as pd

PER_BUILDING = Path(__file__).resolve().parents[1] / "results" / "lead" / "per_building.csv"


def main() -> None:
    r = pd.read_csv(PER_BUILDING)
    n = len(r)
    rng = np.random.default_rng(2026)
    w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(2000)])
    for limit in ("z2.5", "1%", "5%"):
        for kind in ("normal", "any", "long"):
            days = r[kind].to_numpy(float)
            a, b = (r[f"{m}|{limit}|{kind}"].to_numpy(float) for m in ("drift_recal", "static"))
            lo, hi = np.percentile(100 * (w @ (a - b)) / (w @ days), [2.5, 97.5])
            print(f"{limit:5s} {kind:7s} {100 * (a - b).sum() / days.sum():+.1f} ({lo:+.1f} to {hi:+.1f})")


if __name__ == "__main__":
    main()
