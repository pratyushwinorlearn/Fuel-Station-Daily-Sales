"""Synthetic data, model and monitoring tests that run without the course CSVs."""

import numpy as np
import pandas as pd
import pytest

from src.fuel_sales.audit import audit_frames
from src.fuel_sales.cleaning import model_features
from src.fuel_sales.inputs import FEATURES, read_data
from src.fuel_sales.modeling import fit_model, initial_split
from src.fuel_sales.monitoring import later_split, promote_v2, psi
from src.fuel_sales.pipeline import champion_predictions


@pytest.fixture
def samples():
    count = 20
    return pd.DataFrame({
        "record_id": [f"TEST-{number:02}" for number in range(count)],
        "date": pd.date_range("2026-01-01", periods=count),
        "highway_distance_km": np.arange(count) / 10,
        "nearby_pumps": [3, 4] * 10,
        "price_rs": np.linspace(98, 107, count),
        "trucks_passing": np.arange(count) * 20 + 200,
        "temp_c": [30.0, 31.0] * 10,
        "staff": [4.0, 6.0] * 10,
        "ownership": ["public_sector", "private"] * 10,
        "zone": ["City", "Highway"] * 10,
        "litres_per_day": np.arange(count) * 250 + 3000,
    })


def test_audit_defines_each_issue_and_detects_injected_anomalies(samples):
    train = samples.copy()
    train.loc[:1, "staff"] = -1
    train.loc[train["zone"].eq("City"), "highway_distance_km"] *= 1000
    train["temp_c"] = 33.0
    train["post_event_measurement"] = train["litres_per_day"]
    train.loc[0, "ownership"] = " PUBLIC_SECTOR "
    train = pd.concat([train, train.iloc[[1]]], ignore_index=True)
    findings = audit_frames(train, samples, samples.drop(columns="litres_per_day"))["data_issues"]
    assert findings["leaking_column"] == {"present": True, "column": "post_event_measurement"}
    assert findings["unit_mixup"] == {"present": True, "column": "highway_distance_km", "group_value": "City", "factor": 1000}
    assert findings["sentinel_value"] == {"present": True, "column": "staff", "value": -1, "count": 3}
    assert findings["duplicate_rows"] == {"present": True, "count": 1}
    assert findings["stuck_sensor"] == {"present": True, "column": "temp_c", "start_date": "2026-01-01", "end_date": "2026-01-20"}
    assert findings["spelling_variants"] == {"present": True, "column": "ownership", "true_levels": 2}
    assert findings["target_typos"] == {"present": False, "count": None}


def test_csv_validation_rejects_bad_dates_and_target_in_unlabelled_input(tmp_path, samples):
    path = tmp_path / "sample.csv"
    samples.to_csv(path, index=False)
    assert read_data(path, labelled=True).equals(samples)
    with pytest.raises(ValueError, match="unexpected schema"):
        read_data(path, labelled=False)
    samples["date"] = "29-02-2026"
    samples.to_csv(path, index=False)
    with pytest.raises(ValueError, match="doesn't match format"):
        read_data(path, labelled=True)


def test_fit_preprocess_and_infer_without_id_date_or_target(samples):
    data = samples.copy()
    data.loc[0, "staff"] = np.nan
    settings = {"ridge_alpha": 0.01, "interaction_ridge_alpha": 1.0,
                "boosting_iterations": 5, "random_seed": 237}
    model = fit_model("ridge", settings, data)
    matrix = model_features(data)
    medians = model.named_steps["features"].named_transformers_["numeric"].named_steps["impute"].statistics_
    assert tuple(matrix) == FEATURES
    assert medians[-1] == data["staff"].median()
    predictions = model.predict(matrix)
    assert np.isfinite(predictions).all() and (predictions >= 0).all()
    assert predictions[-1] > predictions[0]

    unseen = data.iloc[[5, 0, 2]].drop(columns=["date", "litres_per_day"])
    output = champion_predictions(unseen, model)
    assert list(output.columns) == ["record_id", "prediction"]
    assert output["record_id"].tolist() == unseen["record_id"].tolist()
    np.testing.assert_allclose(output["prediction"], model.predict(model_features(unseen)))


def test_chronological_splits_and_stable_order_for_boundary_ties(samples):
    crossed_dates = samples.copy()
    crossed_dates.loc[14, "date"] = crossed_dates.loc[13, "date"]
    shuffled = crossed_dates.sample(frac=1, random_state=12)
    fit, check = initial_split(shuffled, 0.2)
    assert fit["date"].max() < check["date"].min()
    later_fit, later_check = later_split(shuffled, 0.7)
    assert (len(later_fit), len(later_check)) == (14, 6)
    assert later_fit["date"].max() == later_check["date"].min()
    boundary = shuffled.loc[shuffled["date"].eq(later_fit["date"].max()), "record_id"].tolist()
    assert [later_fit.iloc[-1]["record_id"], later_check.iloc[0]["record_id"]] == boundary


def test_psi_counts_extremes_and_promotion_requires_full_twelve_percent():
    stable = pd.Series(range(10))
    assert psi(stable, stable) == 0
    assert psi(stable, stable + 100) > psi(stable, stable + 1) > 0
    assert psi(pd.Series([1, 1, 1]), pd.Series([9, 9, 9])) > 0
    assert promote_v2(100, 88, 0.12)
    assert not promote_v2(100, 88.0001, 0.12)
    assert not promote_v2(0, 0, 0.12)
    with pytest.raises(ValueError, match="finite"):
        promote_v2(100, float("nan"), 0.12)
