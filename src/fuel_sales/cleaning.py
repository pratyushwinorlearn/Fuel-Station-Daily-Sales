"""MP237 feature preparation and reproducible training-data repairs."""

import logging

import pandas as pd

from .inputs import FEATURES, OWNERSHIPS, TARGET, ZONES


LOGGER = logging.getLogger(__name__)


def normalize_ownership(values: pd.Series) -> pd.Series:
    """Return a Series with the same index and canonical ownership labels."""
    return (
        values.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .replace({"pub.": "public_sector", "pri.": "private", "coo.": "cooperative"})
    )


def clean_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a feature-prepared copy. Accept data without a training target."""
    cleaned = frame.copy()
    cleaned["ownership"] = normalize_ownership(cleaned["ownership"])
    return cleaned


def clean_train(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare original training data and preserve its row order and IDs."""
    deduplicated = frame.drop_duplicates()
    cleaned = clean_features(deduplicated)
    sentinel = cleaned["staff"].eq(-1)
    cleaned["staff"] = cleaned["staff"].mask(sentinel)
    typos = target_typo_mask(cleaned[TARGET])
    corrected = cleaned.loc[typos, TARGET].div(10)
    if not corrected.empty:
        if corrected.mod(1).ne(0).any():
            cleaned[TARGET] = cleaned[TARGET].astype(float)
        cleaned.loc[typos, TARGET] = corrected.astype(cleaned[TARGET].dtype)
    LOGGER.info(
        "Training repair rows=%d duplicates=%d staff_missing=%d target_typos=%d ownership_normalized=%d",
        len(cleaned),
        len(frame) - len(cleaned),
        sentinel.sum(),
        typos.sum(),
        deduplicated["ownership"].ne(cleaned["ownership"]).sum(),
    )
    return cleaned


def target_typo_mask(target: pd.Series) -> pd.Series:
    """Find a small separated upper tail whose values return to range after /10."""
    ordered = target.dropna().sort_values().reset_index(drop=True)
    if len(ordered) < 2:
        return pd.Series(False, index=target.index)
    ratios = ordered.div(ordered.shift()).iloc[1:]
    min_tail_start = len(ordered) - max(1, int(len(ordered) * 0.05))
    upper_tail = ratios.loc[min_tail_start:]
    for position in upper_tail.loc[upper_tail.ge(3)].sort_values(ascending=False).index:
        corrected = ordered.iloc[position:].div(10)
        if corrected.between(ordered.iloc[0], ordered.iloc[position - 1]).all():
            return target.ge(ordered.iloc[position])
    return pd.Series(False, index=target.index)


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Select only the fields available in the online contract."""
    features = clean_features(frame).loc[:, list(FEATURES)]
    for column, levels in (("ownership", OWNERSHIPS), ("zone", ZONES)):
        if not features[column].isin(levels).all():
            raise ValueError(f"Unexpected or missing categories in {column}")
    return features
