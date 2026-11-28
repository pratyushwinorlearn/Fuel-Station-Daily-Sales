"""MP237 drift measurements and the chronological retraining gate."""

import numpy as np
import pandas as pd

from .inputs import CATEGORICAL, NUMERIC, TARGET, ZONES
from .modeling import mae


def psi(reference: pd.Series, observed: pd.Series, bins: int = 10) -> float:
    """Use equally spaced reference bins, open tails and half-count smoothing."""
    reference = reference.dropna().to_numpy()
    observed = observed.dropna().to_numpy()
    if not len(reference) or not len(observed) or bins < 2:
        raise ValueError("PSI requires nonempty samples and at least two bins")
    low, high = reference.min(), reference.max()
    if low == high:
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, bins + 1)
    edges[[0, -1]] = [-np.inf, np.inf]
    expected = np.histogram(reference, edges)[0] + 0.5
    actual = np.histogram(observed, edges)[0] + 0.5
    expected /= expected.sum()
    actual /= actual.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def later_split(later: pd.DataFrame, fit_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Break same-day ties by original CSV order, using the exact row fraction."""
    ordered = later.sort_values("date", kind="stable")
    split = int(len(ordered) * fit_fraction)
    if not 0 < split < len(ordered):
        raise ValueError("The later fit and check subsets must both have rows")
    return ordered.iloc[:split], ordered.iloc[split:]


def promote_v2(v1_mae: float, v2_mae: float, minimum_improvement: float) -> bool:
    if not np.isfinite([v1_mae, v2_mae]).all() or min(v1_mae, v2_mae) < 0:
        raise ValueError("Comparison MAEs must be finite and nonnegative")
    if not 0 < minimum_improvement < 1:
        raise ValueError("Promotion improvement must be between zero and one")
    return bool(v1_mae > 0 and v2_mae <= v1_mae * (1 - minimum_improvement))


def drift_report(train: pd.DataFrame, later: pd.DataFrame, v1, settings: dict) -> dict:
    scores = {column: psi(train[column], later[column], settings["psi_bins"]) for column in NUMERIC}
    group_mae = {zone: mae(v1, later.loc[later["zone"].eq(zone)]) for zone in ZONES}
    categorical = {}
    for column in CATEGORICAL:
        reference, observed = train[column].value_counts(normalize=True).align(
            later[column].value_counts(normalize=True), fill_value=0
        )
        categorical[column] = {
            "train_share": reference.to_dict(),
            "later_share": observed.to_dict(),
            "total_variation": float(reference.sub(observed).abs().sum() / 2),
        }
    return {
        "psi": scores,
        "most_drifted_feature": max(scores, key=scores.get),
        "target_psi": psi(train[TARGET], later[TARGET], settings["psi_bins"]),
        "numeric_missing": {
            "train": train[list(NUMERIC)].isna().sum().to_dict(),
            "later": later[list(NUMERIC)].isna().sum().to_dict(),
        },
        "categorical_drift": categorical,
        "mae_by_group": group_mae,
        "worst_served_group": max(group_mae, key=group_mae.get),
        "mae_v1_all_later": mae(v1, later),
        "later_zero_targets": int(later[TARGET].eq(0).sum()),
    }
