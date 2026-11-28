"""FastAPI prediction service for the exported MP237 champion."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.fuel_sales.cleaning import model_features
from src.fuel_sales.inputs import load_paths


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    highway_distance_km: float = Field(..., ge=0, strict=True)
    nearby_pumps: float = Field(..., ge=0, multiple_of=1, strict=True)
    price_rs: float = Field(..., ge=0, le=150, strict=True)
    trucks_passing: float = Field(..., ge=0, multiple_of=1, strict=True)
    temp_c: float = Field(..., strict=True)
    staff: float = Field(..., ge=1.5, strict=True)
    ownership: Literal["public_sector", "private", "cooperative"]
    zone: Literal["Highway", "City", "Industrial"]


class PredictResponse(BaseModel):
    prediction: float


class ModelInfo(BaseModel):
    name: str
    version: int
    run_id: str


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "details", {}),
        }
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, allow_nan=False)


LOGGER = logging.getLogger("mp237.prediction")
if not LOGGER.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    LOGGER.addHandler(handler)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


def create_app(model_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(api: FastAPI):
        bundle = joblib.load(model_path or load_paths()["champion"])
        if not callable(getattr(bundle.get("model"), "predict", None)):
            raise RuntimeError("Compiled model artifact has no predictor")
        api.state.bundle = bundle
        api.state.info = ModelInfo.model_validate(bundle)
        yield

    api = FastAPI(title="MP237 Fuel Sales", version="1.0", lifespan=lifespan)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        # Client-supplied values such as nonfinite numbers cannot be echoed as JSON.
        details = [{key: item[key] for key in ("loc", "type", "msg")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/model", response_model=ModelInfo)
    def model_info(request: Request) -> ModelInfo:
        return request.app.state.info

    @api.post("/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest, request: Request) -> PredictResponse:
        started = perf_counter()
        bundle = request.app.state.bundle
        details = {"model_name": bundle["name"], "model_version": bundle["version"], "run_id": bundle["run_id"]}
        try:
            frame = model_features(pd.DataFrame([payload.model_dump()]))
            prediction = float(bundle["model"].predict(frame)[0])
            if not math.isfinite(prediction) or prediction < 0:
                raise ValueError("Prediction must be finite and nonnegative")
        except Exception as error:
            LOGGER.exception("prediction_failed", extra={"details": details})
            raise HTTPException(status_code=500, detail="Prediction failed") from error
        LOGGER.info("prediction", extra={"details": {
            **details, "prediction_litres": prediction, "latency_ms": round((perf_counter() - started) * 1000, 3),
        }})
        return PredictResponse(prediction=prediction)

    return api


app = create_app()

