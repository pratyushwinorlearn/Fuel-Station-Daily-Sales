"""Check a running MP237 API against the exported champion via HTTP."""

from argparse import ArgumentParser
import json
import math
from time import monotonic, sleep

import httpx
import joblib
import pandas as pd

from .cleaning import model_features
from .inputs import EXAMPLE, load_paths


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    bundle = joblib.load(load_paths()["champion"])
    expected = float(bundle["model"].predict(model_features(pd.DataFrame([EXAMPLE])))[0])
    with httpx.Client(base_url=args.url, timeout=5, trust_env=False) as client:
        deadline = monotonic() + 45
        while True:
            try:
                health = client.get("/health")
                if health.is_success:
                    break
            except httpx.RequestError:
                if monotonic() >= deadline:
                    raise
            if monotonic() >= deadline:
                raise RuntimeError("The API did not become healthy within 45 seconds")
            sleep(1)
        if health.json().get("status") != "ok":
            raise RuntimeError(f"Unexpected health response {health.text}")

        info = client.get("/model").raise_for_status().json()
        if info != {field: bundle[field] for field in ("name", "version", "run_id")}:
            raise RuntimeError(f"The running API has unexpected model metadata {info}")
        client.get("/docs").raise_for_status()
        prediction = client.post("/predict", json=EXAMPLE).raise_for_status().json()["prediction"]
        if not math.isclose(prediction, expected, rel_tol=1e-12, abs_tol=1e-9):
            raise RuntimeError(f"Expected {expected} litres from the champion, received {prediction}")

        errors = {
            field: client.post("/predict", json={**EXAMPLE, field: value}).status_code
            for field, value in (("price_rs", 150.01), ("staff", 1.49))
        }
        if set(errors.values()) != {422}:
            raise RuntimeError(f"Expected 422 validation responses, received {errors}")
        print(json.dumps({
            "health": health.status_code, "prediction": prediction, "validation": errors,
            "swagger": 200, "model": info,
        }))


if __name__ == "__main__":
    main()
