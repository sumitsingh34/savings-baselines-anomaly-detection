"""Daily baseline regression in the style of IPMVP Option C, and the alert thresholds.

Fits `value ~ hdd65 + cdd65 + is_weekend + month_dummies` using OLS
from statsmodels. A fitted model is a dict of coefficients indexed
by feature name; prediction is a dot product using the same feature builder.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Default alert thresholds on |z| in the software that contains the detector.
WARNING_Z = 2.5
CRITICAL_Z = 4.0

FORMULA = "value ~ hdd65 + cdd65 + is_weekend + C(month)"

# Explicit feature order — month_2..month_12 (month_1 is the reference level).
_MONTH_FEATURES = [f"month_{m}" for m in range(2, 13)]
_FEATURE_NAMES: list[str] = [
    "intercept",
    "hdd65",
    "cdd65",
    "is_weekend",
    *_MONTH_FEATURES,
]


@dataclass(frozen=True, slots=True)
class FitResult:
    coefficients: dict[str, float]
    feature_names: list[str]
    r_squared: float
    cv_rmse: float
    nmbe: float
    n_observations: int


@dataclass(frozen=True, slots=True)
class QualityMetrics:
    cv_rmse: float
    nmbe: float


def _design_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build the design matrix matching _FEATURE_NAMES order."""
    n = len(df)
    x = np.zeros((n, len(_FEATURE_NAMES)), dtype=float)
    x[:, 0] = 1.0  # intercept
    x[:, 1] = df["hdd65"].to_numpy(dtype=float)
    x[:, 2] = df["cdd65"].to_numpy(dtype=float)
    x[:, 3] = df["is_weekend"].to_numpy(dtype=float)
    months = df["month"].to_numpy(dtype=int)
    for i, m in enumerate(range(2, 13)):
        x[:, 4 + i] = (months == m).astype(float)
    return x


def fit_option_c(df: pd.DataFrame) -> FitResult:
    """Fit OLS on `value ~ hdd65 + cdd65 + is_weekend + C(month)`.

    Returns coefficients keyed by feature_name + fit quality metrics.
    Raises ValueError if n < 30. The evaluation itself asks for more days
    (MIN_TRAIN_DAYS in experiment.py).
    """
    if len(df) < 30:
        raise ValueError(
            f"need at least 30 observations to fit a baseline, got {len(df)}"
        )
    y = df["value"].to_numpy(dtype=float)
    x = _design_matrix(df)

    model = sm.OLS(y, x).fit()
    coeffs = {name: float(model.params[i]) for i, name in enumerate(_FEATURE_NAMES)}

    predicted = model.predict(x)
    quality = compute_quality(y, predicted)

    return FitResult(
        coefficients=coeffs,
        feature_names=list(_FEATURE_NAMES),
        r_squared=float(model.rsquared),
        cv_rmse=quality.cv_rmse,
        nmbe=quality.nmbe,
        n_observations=len(df),
    )


def predict_from_coefficients(
    *,
    coefficients: dict[str, float],
    feature_names: list[str],
    df: pd.DataFrame,
) -> np.ndarray:
    """Dot product on the same design matrix shape the fit used."""
    x = _design_matrix(df)
    # Reorder coefficients to match feature_names.
    beta = np.array([coefficients[name] for name in feature_names], dtype=float)
    return x @ beta


def compute_quality(
    actual: np.ndarray | pd.Series, predicted: np.ndarray | pd.Series
) -> QualityMetrics:
    """CV(RMSE) and NMBE, rounded to six decimals.

    - CV(RMSE) = RMSE / mean(actual)
    - NMBE = sum(actual - predicted) / sum(actual)
    """
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if len(a) == 0:
        return QualityMetrics(cv_rmse=0.0, nmbe=0.0)
    mean_actual = float(a.mean())
    if mean_actual == 0:
        return QualityMetrics(cv_rmse=0.0, nmbe=0.0)
    rmse = float(np.sqrt(np.mean((a - p) ** 2)))
    cv_rmse = rmse / mean_actual
    nmbe = float((a - p).sum() / a.sum())
    return QualityMetrics(cv_rmse=round(cv_rmse, 6), nmbe=round(nmbe, 6))
