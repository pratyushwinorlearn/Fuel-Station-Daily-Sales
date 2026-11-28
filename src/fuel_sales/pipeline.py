"""Run MP237 training, monitoring, release and verification from the repo root."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
import yaml

from .audit import audit_frames
from .cleaning import clean_features, clean_train, model_features
from .inputs import EXAMPLE, PROJECT_ROOT, TARGET, input_sha256, load_paths, load_settings, read_data
from .modeling import CANDIDATES, fit_model, initial_split, mae
from .monitoring import drift_report, later_split, promote_v2
from .reporting import write_data_findings, write_findings, write_json
from .tracking import TRACKING_URI, load_registered_model, make_artifact_paths_relative


LOGGER = logging.getLogger(__name__)
MODEL_PINS = ["cloudpickle==3.1.3", "numpy==2.2.6", "pandas==2.2.3", "scikit-learn==1.7.2"]


def fingerprint(digest: str, settings: dict) -> str:
    config = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return sha256(f"{digest}:{config}".encode("utf-8")).hexdigest()


def registry_version(client: MlflowClient, name: str, version: int, key: str):
    try:
        current = client.get_model_version(name, str(version))
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    if current.tags.get("release_key") != key:
        raise RuntimeError(f"Registry v{version} was built with different inputs or parameters. Use a fresh registry for a new release.")
    return current


def register_model(client: MlflowClient, model, name: str, version: int, key: str, run_id: str, fit_rows: int):
    example = pd.DataFrame([EXAMPLE])
    with mlflow.start_run(run_id=run_id):
        mlflow.log_param("registered_fit_rows", fit_rows)
        info = mlflow.sklearn.log_model(
            model,
            name=f"v{version}",
            input_example=example,
            signature=infer_signature(example, model.predict(example)),
            serialization_format="cloudpickle",
            pip_requirements=MODEL_PINS,
        )
    registered = mlflow.register_model(info.model_uri, name, tags={"release_key": key})
    if int(registered.version) != version:
        raise RuntimeError(f"Expected registry v{version}, got v{registered.version}")
    return client.get_model_version(name, str(version))


def report_period(frame: pd.DataFrame) -> dict:
    return {
        "rows": len(frame),
        "first_date": frame["date"].min().date().isoformat(),
        "last_date": frame["date"].max().date().isoformat(),
    }


def train_v1(client: MlflowClient, train: pd.DataFrame, settings: dict, digest: str):
    tracking = settings["tracking"]
    training = settings["training"]
    key = fingerprint(digest, training)
    fit_rows, check_rows = initial_split(train, training["validation_fraction"])
    candidate_results = []
    name = tracking["model_name"]
    version = registry_version(client, name, 1, key)
    if version:
        recorded = {}
        for experiment_name in (tracking["baseline_experiment"], tracking["initial_experiment"]):
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise RuntimeError(f"Missing MLflow experiment {experiment_name}")
            runs = client.search_runs(
                [experiment.experiment_id],
                filter_string=f"tags.release_key = '{key}' AND status = 'FINISHED'",
                order_by=["attributes.start_time DESC"],
            )
            for run in runs:
                candidate = run.data.params["candidate"]
                if "mae_validation" in run.data.metrics and (candidate not in recorded or run.info.run_id == version.run_id):
                    recorded[candidate] = {
                        "candidate": candidate, "mae_validation": run.data.metrics["mae_validation"],
                        "run_id": run.info.run_id, "experiment_id": run.info.experiment_id,
                    }
        candidate_results = list(recorded.values())
    else:
        for candidate in CANDIDATES:
            experiment = tracking["baseline_experiment"] if candidate == "median" else tracking["initial_experiment"]
            mlflow.set_experiment(experiment)
            with mlflow.start_run(run_name=candidate, tags={"release_key": key, "mlflow.user": "MP237 pipeline"}) as run:
                mlflow.log_params({"data_sha256": digest, "candidate": candidate, **training, "fit_rows": len(fit_rows)})
                model = fit_model(candidate, training, fit_rows)
                score = mae(model, check_rows)
                mlflow.log_metric("mae_validation", score)
                LOGGER.info("v1 candidate=%s validation_mae=%.3f", candidate, score)
                candidate_results.append({
                    "candidate": candidate, "mae_validation": score, "run_id": run.info.run_id,
                    "experiment_id": run.info.experiment_id,
                })
        winner = min(candidate_results, key=lambda result: result["mae_validation"])
        final_model = fit_model(winner["candidate"], training, train)
        version = register_model(client, final_model, name, 1, key, winner["run_id"], len(train))
        LOGGER.info("Registered initial model %s v1 run=%s", name, version.run_id)
    try:
        client.get_model_version_by_alias(name, "champion")
    except MlflowException as error:
        if error.error_code not in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            raise
        client.set_registered_model_alias(name, "champion", "1")
    winning_run = client.get_run(version.run_id)
    winner = winning_run.data.params["candidate"]
    experiment = client.get_experiment(winning_run.info.experiment_id)
    details = {
        "experiment_name": experiment.name,
        "experiment_id": experiment.experiment_id,
        "best_run_id": version.run_id,
        "selected_candidate": winner,
        "candidates": sorted(candidate_results, key=lambda result: CANDIDATES.index(result["candidate"])),
        "fit": report_period(fit_rows),
        "validation": report_period(check_rows),
        "refit_rows": len(train),
    }
    return details


def monitor_and_retrain(client: MlflowClient, train: pd.DataFrame, later: pd.DataFrame, settings: dict,
                        digests: dict, v1_details: dict) -> tuple[dict, dict]:
    tracking = settings["tracking"]
    monitoring = settings["monitoring"]
    name = tracking["model_name"]
    v1 = load_registered_model(f"models:/{name}/1")
    drift = drift_report(train, later, v1, monitoring)
    later_fit, later_check = later_split(later, monitoring["later_fit_fraction"])
    combined = pd.concat([train, later_fit], ignore_index=True)
    key = fingerprint(digests["train"] + digests["later"], {
        "training": settings["training"], "monitoring": monitoring, "v1_run": v1_details["best_run_id"],
    })
    v2 = registry_version(client, name, 2, key)
    before = mae(v1, later_check)
    if v2:
        after = mae(load_registered_model(f"models:/{name}/2"), later_check)
    else:
        candidate = v1_details["selected_candidate"]
        mlflow.set_experiment(tracking["monitoring_experiment"])
        with mlflow.start_run(run_name="v2-retrain", tags={"release_key": key, "mlflow.user": "MP237 pipeline"}) as run:
            mlflow.log_params({
                "data_sha256": digests["train"], "later_sha256": digests["later"],
                "candidate": candidate, "fit_rows": len(combined),
                **settings["training"], **monitoring,
            })
            retrained = fit_model(candidate, settings["training"], combined)
            after = mae(retrained, later_check)
            mlflow.log_metrics({
                "mae_v1_on_check": before, "mae_v2_on_check": after,
                "mae_v1_all_later": drift["mae_v1_all_later"],
                **{f"mae_v1_{zone.lower()}": score for zone, score in drift["mae_by_group"].items()},
                **{f"psi_{column}": score for column, score in drift["psi"].items()},
            })
        v2 = register_model(client, retrained, name, 2, key, run.info.run_id, len(combined))
    promote = promote_v2(before, after, monitoring["minimum_mae_improvement"])
    champion = 2 if promote else 1
    client.set_registered_model_alias(name, "champion", str(champion))
    client.set_tag(v2.run_id, "promotion_decision", "promote" if promote else "keep")
    LOGGER.info("Drift feature=%s worst_zone=%s; v1_mae=%.3f v2_mae=%.3f champion=v%d",
                drift["most_drifted_feature"], drift["worst_served_group"], before, after, champion)
    tracking_report = {
        "experiment_name": v1_details["experiment_name"],
        "best_run_id": v1_details["best_run_id"],
        "registered_model_name": name,
        "champion_version": champion,
    }
    return tracking_report, {
        **drift,
        "later_fit": report_period(later_fit),
        "later_check": report_period(later_check),
        "v2_fit_rows": len(combined),
        "v2_run_id": v2.run_id,
        "v2_experiment_id": client.get_run(v2.run_id).info.experiment_id,
        "mae_v1_on_check": before,
        "mae_v2_on_check": after,
        "relative_improvement": (before - after) / before if before else None,
        "decision": "promote" if promote else "keep",
    }


def champion_predictions(holdout: pd.DataFrame, model) -> pd.DataFrame:
    predictions = model.predict(model_features(holdout))
    output = pd.DataFrame({"record_id": holdout["record_id"], "prediction": predictions})
    if not output["record_id"].is_unique or not np.isfinite(predictions).all() or (predictions < 0).any():
        raise ValueError("Holdout must have unique IDs and finite, nonnegative predictions")
    return output


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        output = Path(directory) / path.name
        frame.to_csv(output, index=False, lineterminator="\n")
        output.replace(path)


def export_champion(client: MlflowClient, paths: dict, name: str) -> dict:
    version = client.get_model_version_by_alias(name, "champion")
    model = load_registered_model(f"models:/{name}@champion")
    holdout = read_data(paths["holdout"], labelled=False)
    predictions = champion_predictions(holdout, model)
    bundle = {"model": model, "name": name, "version": int(version.version), "run_id": version.run_id}
    path = paths["champion"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        output = Path(directory) / path.name
        joblib.dump(bundle, output, compress=3)
        output.replace(path)
    save_csv(predictions, paths["predictions"])
    verify_outputs(paths, name)
    LOGGER.info("Exported %d ordered holdout predictions from %s v%s", len(predictions), name, version.version)
    return {"rows": len(predictions), "champion_run_id": version.run_id, "columns": list(predictions.columns)}


def verify_outputs(paths: dict, name: str) -> None:
    holdout = read_data(paths["holdout"], labelled=False)
    model = load_registered_model(f"models:/{name}@champion")
    expected = champion_predictions(holdout, model)
    actual = pd.read_csv(paths["predictions"], dtype={"record_id": str}, float_precision="round_trip")
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-12, atol=1e-9)
    bundle = joblib.load(paths["champion"])
    alias = MlflowClient().get_model_version_by_alias(name, "champion")
    if (bundle["name"], bundle["version"], bundle["run_id"]) != (name, int(alias.version), alias.run_id):
        raise ValueError("The service artifact is out of sync with the champion alias")
    np.testing.assert_allclose(bundle["model"].predict(model_features(holdout)), expected["prediction"], rtol=0, atol=0)


def verify_release(client: MlflowClient, paths: dict, settings: dict) -> None:
    evidence = json.loads(paths["metrics"].read_text(encoding="utf-8"))
    for source, digest in evidence["input_sha256"].items():
        if input_sha256(paths[source]) != digest:
            raise ValueError(f"{source} was changed after the pipeline run")
    findings = yaml.safe_load(paths["findings"].read_text(encoding="utf-8"))
    raw_train = read_data(paths["train"], labelled=True)
    later = read_data(paths["later"], labelled=True)
    audit = audit_frames(raw_train, later, pd.read_csv(paths["holdout"], nrows=0))
    if findings["data_issues"] != audit["data_issues"] or findings["tracking"] != evidence["tracking"]:
        raise ValueError("The findings report does not match the audit or model release")

    name = settings["tracking"]["model_name"]
    monitoring = settings["monitoring"]
    recorded = evidence["monitoring"]
    v1 = load_registered_model(f"models:/{name}/1")
    v2 = load_registered_model(f"models:/{name}/2")
    later_fit, later_check = later_split(later, monitoring["later_fit_fraction"])
    before, after = mae(v1, later_check), mae(v2, later_check)
    observed = drift_report(clean_train(raw_train), later, v1, monitoring)
    for label in ("psi", "mae_by_group"):
        np.testing.assert_allclose(
            list(observed[label].values()), list(findings["monitoring"][label].values()), rtol=1e-12, atol=1e-9
        )
    np.testing.assert_allclose(
        [before, after],
        [findings["monitoring"]["mae_v1_on_check"], findings["monitoring"]["mae_v2_on_check"]],
        rtol=1e-12, atol=1e-9,
    )
    promote = promote_v2(before, after, monitoring["minimum_mae_improvement"])
    alias = client.get_model_version_by_alias(name, "champion")
    if int(alias.version) != (2 if promote else 1) or findings["monitoring"]["decision"] != ("promote" if promote else "keep"):
        raise ValueError("Registry alias or decision does not follow the promotion rule")
    if any(findings["monitoring"][label] != observed[label] for label in ("most_drifted_feature", "worst_served_group")):
        raise ValueError("Findings drift or zone result does not match recalculation")
    if (report_period(later_fit), report_period(later_check)) != (recorded["later_fit"], recorded["later_check"]):
        raise ValueError("The later fit and check periods changed")

    run_ids = [result["run_id"] for result in evidence["v1"]["candidates"]] + [recorded["v2_run_id"]]
    for run_id in run_ids:
        run = client.get_run(run_id)
        if (run.info.status != "FINISHED" or run.data.params.get("data_sha256") != evidence["input_sha256"]["train"]
                or not any("mae" in metric for metric in run.data.metrics)):
            raise ValueError(f"Run {run_id} is missing release evidence")
    verify_outputs(paths, name)
    LOGGER.info("Verified input fingerprints, findings, registry runs, drift, retraining, prediction CSV and champion parity")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=["all", "train", "monitor", "predict", "verify"])
    args = parser.parse_args()
    if Path.cwd().resolve() != PROJECT_ROOT:
        parser.error("Run the pipeline from the repository root")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = load_settings()
    if settings["target"] != TARGET:
        parser.error(f"The project target must be {TARGET}")
    paths = load_paths()
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()
    name = settings["tracking"]["model_name"]
    if args.stage == "verify":
        verify_release(client, paths, settings)
        return
    if args.stage == "predict":
        holdout = export_champion(client, paths, name)
        if paths["metrics"].is_file():
            evidence = json.loads(paths["metrics"].read_text(encoding="utf-8"))
            alias = client.get_model_version_by_alias(name, "champion")
            if (evidence["input_sha256"]["holdout"] == input_sha256(paths["holdout"])
                    and evidence["tracking"]["champion_version"] == int(alias.version)):
                write_json(paths["metrics"], {**evidence, "holdout": holdout})
        return

    sources = ("train", "later", "holdout")
    digests = {source: input_sha256(paths[source]) for source in sources}
    raw_train = read_data(paths["train"], labelled=True)
    later = read_data(paths["later"], labelled=True)
    audit = audit_frames(raw_train, later, pd.read_csv(paths["holdout"], nrows=0))
    write_data_findings(paths["findings"], audit["data_issues"])
    write_json(paths["audit_report"], {"data_sha256": digests["train"], **audit})
    train = clean_train(raw_train)
    if not train["record_id"].is_unique or not later["record_id"].is_unique:
        raise ValueError("Distinct records cannot share an ID")
    if not set(train["record_id"]).isdisjoint(later["record_id"]) or train["date"].max() >= later["date"].min():
        raise ValueError("Train and later must have disjoint records and strictly ordered periods")
    save_csv(train, paths["cleaned_train"])
    v1 = train_v1(client, train, settings, digests["train"])
    if args.stage == "train":
        write_findings(paths["findings"], {"tracking": {
            "experiment_name": v1["experiment_name"], "best_run_id": v1["best_run_id"],
            "registered_model_name": name,
            "champion_version": int(client.get_model_version_by_alias(name, "champion").version),
        }})
        make_artifact_paths_relative()
        return
    tracking, monitoring = monitor_and_retrain(client, train, clean_features(later), settings, digests, v1)
    findings = yaml.safe_load(paths["findings"].read_text(encoding="utf-8"))
    write_findings(paths["findings"], {
        "tracking": tracking, "monitoring": {field: monitoring[field] for field in findings["monitoring"]},
    })
    evidence = {"input_sha256": digests, "tracking": tracking, "v1": v1, "monitoring": monitoring}
    make_artifact_paths_relative()
    if args.stage == "all":
        evidence["holdout"] = export_champion(client, paths, name)
    if {source: input_sha256(paths[source]) for source in sources} != digests:
        raise ValueError("A raw input changed while the pipeline was running")
    if args.stage == "monitor" and paths["metrics"].is_file():
        previous = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        if previous["tracking"] == tracking and previous["input_sha256"] == digests and "holdout" in previous:
            evidence["holdout"] = previous["holdout"]
    write_json(paths["metrics"], evidence)


if __name__ == "__main__":
    main()
