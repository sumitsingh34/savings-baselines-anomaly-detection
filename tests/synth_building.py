"""Synthetic daily energy with known coefficients, for the tests.

Produces a DataFrame with known ground truth so tests can assert that
the fitted regression recovers the original coefficients. The shape
matches what the baseline regression reads.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd


def generate_synthetic_energy(
    *,
    start: date = date(2025, 1, 1),
    days: int = 365,
    alpha: float = 50.0,
    beta_hdd: float = 2.5,
    beta_cdd: float = 3.0,
    weekend_effect: float = -10.0,
    noise_sigma: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """value = alpha + beta_hdd*hdd + beta_cdd*cdd + weekend_effect*is_weekend + N(0, sigma)

    Uses a simple sinusoidal NYC-shaped weather pattern so HDD and CDD
    both have meaningful variance — a flat temperature series would
    make the regression matrix rank-deficient.
    """
    rng = np.random.default_rng(seed)
    day_range = [start + timedelta(days=i) for i in range(days)]

    # Sinusoidal avg temp: min ~25F in Jan, max ~80F in July.
    doy = np.array([d.timetuple().tm_yday for d in day_range], dtype=float)
    temp_f = 52.5 + 27.5 * np.cos(2 * np.pi * (doy - 200) / 365)

    hdd = np.maximum(0.0, 65.0 - temp_f)
    cdd = np.maximum(0.0, temp_f - 65.0)

    dow = np.array([d.weekday() for d in day_range])
    is_weekend = (dow >= 5).astype(int)
    month = np.array([d.month for d in day_range])

    noise = rng.normal(0.0, noise_sigma, size=days)
    value = (
        alpha
        + beta_hdd * hdd
        + beta_cdd * cdd
        + weekend_effect * is_weekend
        + noise
    )

    return pd.DataFrame(
        {
            "day": day_range,
            "value": value,
            "hdd65": hdd,
            "cdd65": cdd,
            "is_weekend": is_weekend,
            "month": month,
        }
    )
