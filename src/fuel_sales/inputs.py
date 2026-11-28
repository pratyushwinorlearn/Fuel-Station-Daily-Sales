"""Resolve the configured project files and fingerprint the raw inputs."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGET = "litres_per_day"
NUMERIC = ("highway_distance_km", "nearby_pumps", "price_rs", "trucks_passing", "temp_c", "staff")
CATEGORICAL = ("ownership", "zone")
FEATURES = NUMERIC + CATEGORICAL
OWNERSHIPS = ("public_sector", "private", "cooperative")
ZONES = ("Highway", "City", "Industrial")
EXAMPLE = {
    "highway_distance_km": 2.5, "nearby_pumps": 4.0, "price_rs": 109.0,
    "trucks_passing": 800.0, "temp_c": 31.0, "staff": 8.0,
    "ownership": "private", "zone": "Highway",
}


def load_settings(root: Path = PROJECT_ROOT) -> dict:
    with (root / "params.yaml").open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_paths(root: Path = PROJECT_ROOT) -> dict[str, Path]:
    """Resolve paths relative to the project, including when invoked elsewhere."""
    return {name: root / path for name, path in load_settings(root)["paths"].items()}


def input_sha256(path: Path) -> str:
    """Return the SHA-256 of the original file bytes."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_data(path: Path, *, labelled: bool) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"record_id": str}, float_precision="round_trip")
    required = {"record_id", "date", *FEATURES}
    if labelled:
        required.add(TARGET)
    missing = required.difference(frame.columns)
    if missing or (not labelled and TARGET in frame.columns):
        raise ValueError(f"{path.name} has an unexpected schema; missing {sorted(missing)}")
    if frame.empty or frame["record_id"].isna().any() or frame["record_id"].str.strip().eq("").any():
        raise ValueError(f"{path.name} must have nonempty records and IDs")
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    if frame["date"].isna().any():
        raise ValueError(f"{path.name} has a missing date")
    fields = [*NUMERIC, *([TARGET] if labelled else [])]
    frame[fields] = frame[fields].apply(pd.to_numeric, errors="raise")
    if np.isinf(frame[fields].to_numpy()).any():
        raise ValueError(f"{path.name} contains an infinite reading")
    return frame
