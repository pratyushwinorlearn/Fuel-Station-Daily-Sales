"""Keep the SQLite tracking snapshot free of machine-specific artifact paths."""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import mlflow.sklearn
from mlflow.models import Model
from mlflow.utils.uri import resolve_uri_if_local


TRACKING_URI = "sqlite:///mlflow.db"


def load_registered_model(uri: str):
    """Load without letting MLflow write download metadata into the release."""
    with TemporaryDirectory() as directory:
        return mlflow.sklearn.load_model(uri, dst_path=directory)


def make_artifact_paths_relative() -> None:
    """Make MLflow 3.15's generated local artifact metadata portable.

    A local artifact URI without a scheme is resolved from the project root.
    Only URIs for this workspace's mlruns directory are eligible for rewriting.
    """
    root = resolve_uri_if_local("mlruns").rstrip("/") + "/"
    locations = (
        ("experiments", "artifact_location"),
        ("runs", "artifact_uri"),
        ("logged_models", "artifact_location"),
        ("model_versions", "storage_location"),
    )
    with closing(sqlite3.connect("mlflow.db")) as database:
        changed = 0
        with database:
            for table, column in locations:
                result = database.execute(
                    f"UPDATE {table} SET {column} = 'mlruns/' || substr({column}, ?) "
                    f"WHERE substr({column}, 1, ?) = ?",
                    (len(root) + 1, len(root), root),
                )
                changed += result.rowcount
        if changed:
            database.execute("VACUUM")
        artifacts = database.execute("SELECT storage_location FROM model_versions").fetchall()
    for (location,) in artifacts:
        if not location or not location.startswith("mlruns/"):
            continue
        metadata = Path(location) / "MLmodel"
        model = Model.load(str(metadata))
        if model.artifact_path and model.artifact_path.startswith(root):
            model.artifact_path = location
            with TemporaryDirectory(dir=metadata.parent) as directory:
                temporary = Path(directory) / metadata.name
                model.save(temporary)
                temporary.replace(metadata)
