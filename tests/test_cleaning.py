"""Synthetic fixture for the group's cleaning unit tests."""

import pandas as pd
from pandas.testing import assert_frame_equal
import pytest

from src.fuel_sales.cleaning import clean_features, clean_train, target_typo_mask

@pytest.fixture
def training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "record_id": ["TEST-B", "TEST-A", "TEST-C"],
            "staff": [12, -1, 3],
            "litres_per_day": [35131, 114500, 5252],
            "ownership": ["Private ", " pub. ", "cooperative"],
        },
        index=[8, 3, 21],
    )


def test_training_repairs_preserve_raw_frame_and_order(training_frame):
    original = training_frame.copy(deep=True)
    clean = clean_train(training_frame)
    assert_frame_equal(training_frame, original)
    assert clean.index.equals(original.index)
    assert clean["record_id"].tolist() == original["record_id"].tolist()
    assert clean["ownership"].tolist() == ["private", "public_sector", "cooperative"]
    assert clean["staff"].isna().tolist() == [False, True, False]
    assert clean["litres_per_day"].tolist() == [35131, 11450, 5252]


def test_training_drops_only_extra_exact_copies(training_frame):
    repeated = pd.concat([training_frame, training_frame.iloc[[1]]], ignore_index=True)
    assert clean_train(repeated)["record_id"].tolist() == training_frame["record_id"].tolist()


def test_inference_changes_spelling_without_requiring_target(training_frame):
    inputs = training_frame.drop(columns="litres_per_day")
    actual = clean_features(inputs)
    assert actual["staff"].equals(inputs["staff"])
    assert actual["ownership"].tolist() == ["private", "public_sector", "cooperative"]
    assert inputs["ownership"].iloc[1] == " pub. "


def test_typo_detector_retains_an_outlier_when_dividing_by_ten_is_implausible():
    assert not target_typo_mask(pd.Series([3000, 3500, 3600, 12000])).any()
