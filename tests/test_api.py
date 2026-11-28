"""Exercise FastAPI with a fitted, synthetic model and a temporary artifact."""

import io
import json

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest

from app.main import LOGGER, create_app
from src.fuel_sales.inputs import FEATURES
from src.fuel_sales.modeling import fit_model


REQUEST = {
    "highway_distance_km": 2.5, "nearby_pumps": 4, "price_rs": 109,
    "trucks_passing": 800, "temp_c": 31, "staff": 8, "ownership": "private", "zone": "Highway",
}


@pytest.fixture
def service(tmp_path):
    frame = pd.DataFrame([
        {**REQUEST, "trucks_passing": count, "litres_per_day": target}
        for count, target in [(100, 1000), (500, 5000), (850, 8500)]
    ])
    model = fit_model("ridge", {"ridge_alpha": 0.01, "interaction_ridge_alpha": 1.0,
                                "boosting_iterations": 5, "random_seed": 237}, frame)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "name": "test-model", "version": 2, "run_id": "test-run"}, path)
    with TestClient(create_app(path)) as client:
        yield client, model


def test_health_prediction_openapi_and_model_metadata(service):
    client, model = service
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").json() == {"name": "test-model", "version": 2, "run_id": "test-run"}
    result = client.post("/predict", json=REQUEST)
    assert result.status_code == 200
    assert result.json()["prediction"] == pytest.approx(model.predict(pd.DataFrame([REQUEST]))[0])
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()["components"]["schemas"]["PredictRequest"]
    assert set(schema["required"]) == set(schema["properties"]) == set(FEATURES)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["price_rs"]["maximum"] == 150
    assert schema["properties"]["staff"]["minimum"] == 1.5


@pytest.mark.parametrize("update", [
    {"price_rs": 150.01}, {"staff": 1.49}, {"temp_c": "warm"}, {"extra": 1},
    {"zone": "Unknown"}, {"nearby_pumps": 1.5}, {"trucks_passing": -1},
])
def test_invalid_input_returns_422_before_prediction(service, update, monkeypatch):
    client, _ = service

    def unexpected_predict(data):
        pytest.fail("An invalid request reached model.predict")

    monkeypatch.setattr(client.app.state.bundle["model"], "predict", unexpected_predict)
    assert client.post("/predict", json={**REQUEST, **update}).status_code == 422


def test_missing_invalid_json_and_boundary_values(service):
    client, _ = service
    assert client.post("/predict", json={key: value for key, value in REQUEST.items() if key != "zone"}).status_code == 422
    raw = json.dumps({**REQUEST, "temp_c": float("nan")})
    assert client.post("/predict", content=raw, headers={"content-type": "application/json"}).status_code == 422
    assert client.post("/predict", json={**REQUEST, "price_rs": 150, "staff": 1.5}).status_code == 200


def test_each_prediction_emits_single_structured_log(service):
    client, _ = service
    capture = io.StringIO()
    handler = LOGGER.handlers[0]
    previous = handler.setStream(capture)
    try:
        result = client.post("/predict", json=REQUEST)
    finally:
        handler.setStream(previous)
    entries = [json.loads(line) for line in capture.getvalue().splitlines()]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["event"] == "prediction" and entry["model_version"] == 2
    assert entry["prediction_litres"] == result.json()["prediction"]
    assert "timestamp" in entry and entry["latency_ms"] >= 0
    assert not set(REQUEST).intersection(entry)
