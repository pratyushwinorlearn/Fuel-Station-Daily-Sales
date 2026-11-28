# Fuel Station Daily Sales (Guwahati)

SCSE3040 MLOps mini project · Group **G024** · Problem **MP237** · Batch **68**

Faculty member · Dr. Amit Soni

The Guwahati Fuel Retailers’ Federation orders tanker loads two days ahead. This pipeline predicts daily litres sold per station from eight operational inputs. Its evaluation metric is mean absolute error (MAE) in litres.

| Member | Enrolment number |
| --- | --- |
| YASHPANDEYraj | S24CSEU2565 |
| ShekharPratyush | S24CSEU2573 |
| ParthKaushik | S24CSEU2575 |
| AngelaGUPTA | S24CSEU2551 |

## Results

| Measurement | Result |
| --- | ---: |
| Initial validation MAE, median baseline | 4,029.22 L |
| Initial validation MAE, selected interaction Ridge | 954.51 L |
| Later check MAE, v1 | 2,136.21 L |
| Later check MAE, v2 | 1,869.68 L |
| Relative improvement and decision | 12.48%, promote v2 |
| Most drifted feature | Price, PSI 2.7607 |
| Worst-served zone on all labelled later rows | Industrial, v1 MAE 3,798.05 L |
| Ordered September predictions | 250 |

The measured results, configuration and exact assignments are in [model_metrics.json](reports/model_metrics.json), [params.yaml](params.yaml) and [PROBLEM.md](PROBLEM.md).

## Repository map

| Location | Purpose |
| --- | --- |
| data/raw/ and .dvc/ | Official holdout, train/later DVC pointers and local cache |
| src/fuel_sales/ | Input validation, audit, cleaning, modeling, monitoring, tracking and release commands |
| mlflow.db and mlruns/ | SQLite tracking, registry metadata and the two registered model flavors |
| models/model.joblib | Champion pipeline and release metadata for the API |
| app/main.py and tests/ | FastAPI service and synthetic-data tests |
| Dockerfile, .github/workflows/ci.yml and k8s/ | Image, GitHub checks and Kubernetes resources |
| reports/ and predictions/ | Findings, reproducible evidence and ordered holdout predictions |
| PROJECT_CHECKLIST.md, FINAL_REPORT.md and VIVA_GUIDE.md | Marking evidence, verification results and demo |

## Python and original data

Run from the project root in PowerShell. Use Python 3.12.

~~~powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt 'dvc==3.67.1'
& $python -m pip check
~~~

Copy the original train.csv and later.csv from G024_MP237.zip into data/raw/ without opening or saving them in Excel. The handbook includes data/raw/holdout_features.csv in Git and lists train.csv and later.csv as DVC pointer files only. This project keeps the DVC cache local. Each team member can populate their cache from the original archive.

~~~powershell
Get-FileHash -Algorithm SHA256 data/raw/*.csv
.\.venv\Scripts\dvc.exe add data/raw/train.csv data/raw/later.csv
.\.venv\Scripts\dvc.exe status
~~~

| Original file | Rows | Expected SHA-256 |
| --- | ---: | --- |
| train.csv | 1,000 | 19d95266fc7eabbc933adbdcc6a2ecb6a9c5d938c9fe412bf8816b6ace673ccc |
| later.csv | 300 | d8ec0abc60de10b519cdaf4b376302d220e0b437f3c2aa7e5d46fa3bc846bb79 |
| holdout_features.csv | 250 | 1ebac37a2060d60d4593243bcb83edd0e9dd6672aedaddb6a2de9e1d7bd5ba8d |

## Audit, train, monitor and release

~~~powershell
& $python -m src.fuel_sales.audit --write-findings
& $python -m src.fuel_sales.pipeline all
& $python -m src.fuel_sales.pipeline verify
& $python -m pytest -q
~~~

The pipeline writes the repaired training table to data/processed/train.csv. The three raw CSVs stay byte-identical. Median imputation and standardization are fitted inside the model. The 820-row initial fit period ends on 24 May and the 180-row validation period runs from 25 May through 30 June. The winner is refit on all 1,000 repaired training rows and recorded as v1. The ID and date support output ordering and validation splits. The predictor uses the eight API inputs, so the calling application must supply those values or its forecasts when ordering ahead.

Monitoring uses 10 equal-width numeric PSI bins based on the cleaned training range, with open tails, a half-count per bin and a separate record of missing rates. It also reports category proportions, target PSI and v1 MAE for each later zone. Retraining adds the earliest 210 later rows and evaluates both models on the last 90. The boundary shares 13 August, with ties resolved by the CSV’s original row order. The promotion gate uses unrounded MAEs.

The individual commands are below. The train and monitor commands reuse registered versions when their input and configuration fingerprints match. After running monitor, run predict to refresh the deployment artifact and the holdout CSV.

~~~powershell
& $python -m src.fuel_sales.pipeline train
& $python -m src.fuel_sales.pipeline monitor
& $python -m src.fuel_sales.pipeline predict
& $python -m src.fuel_sales.pipeline verify
~~~

To demonstrate a fresh fit and registration, use a disposable copy of the repository plus the official raw CSVs. Move that copy’s existing mlflow.db and mlruns/ to a separate backup directory, then run all. A fresh fit generates new MLflow run IDs.

## MLflow

From the project root, start the tracking UI and open it in your browser. [MLflow UI](http://127.0.0.1:5000)

~~~powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
~~~

The SQLite file records five completed runs across the baseline, initial training and retraining experiments. All five runs have a raw train SHA-256 and an MAE metric. Both registered model versions have a signature and a synthetic input example. The relative model artifact paths allow the SQLite snapshot and mlruns/ files to move together. From the root, this command resolves and loads the alias without training data.

~~~powershell
& $python -c "import mlflow; from src.fuel_sales.tracking import TRACKING_URI, load_registered_model; mlflow.set_tracking_uri(TRACKING_URI); print(load_registered_model('models:/mp237-fuel-sales@champion'))"
~~~

## Serve and test

Start the service in one terminal. Run the smoke test in a second terminal from the project root.

~~~powershell
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

~~~powershell
.\.venv\Scripts\python.exe -m src.fuel_sales.smoke
~~~

GET /health returns the status, GET /model returns release metadata, and POST /predict returns prediction in litres. The schema matches the eight client fields. A price over ₹150 or staff below 1.5 returns HTTP 422. Each prediction logs one JSON event to stdout with UTC timestamp, model version, volume and latency. [Swagger documentation](http://127.0.0.1:8000/docs)

The GitHub workflow runs on push. It installs the pinned libraries, runs pip check and pytest, builds the delivery image, and smoke-tests the image over HTTP. The workflow is defined in [ci.yml](.github/workflows/ci.yml).

## Docker

Use Docker with Linux containers. If the host service is running, stop it before using port 8000 for Docker.

~~~powershell
docker build --tag mp237-api:1.0 .
docker run --detach --rm --name mp237-demo --publish 127.0.0.1:8000:8000 mp237-api:1.0
.\.venv\Scripts\python.exe -m src.fuel_sales.smoke
docker logs mp237-demo
docker stop mp237-demo
~~~

## Kubernetes

With an active local kind cluster named mp237-demo, import the locally built image and run the following. For another cluster, make mp237-api:1.0 available to its nodes first.

~~~powershell
kind load docker-image mp237-api:1.0 --name mp237-demo
kubectl --context kind-mp237-demo apply --dry-run=server --validate=strict -f k8s/
kubectl --context kind-mp237-demo apply -f k8s/
kubectl --context kind-mp237-demo rollout status deployment/mp237-api
kubectl --context kind-mp237-demo get deployment,service,pods
kubectl --context kind-mp237-demo port-forward service/mp237-svc 8000:80
~~~

Use the same smoke test in another terminal while port forwarding is active. For cluster and publication verification, see [FINAL_REPORT.md](FINAL_REPORT.md). For the faculty demonstration, see [VIVA_GUIDE.md](VIVA_GUIDE.md).
