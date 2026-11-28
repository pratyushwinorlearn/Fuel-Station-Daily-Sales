# MP237 final verification report

**G024 · Fuel Station Daily Sales (Guwahati) · 28 November 2026, IST**

The local MLOps pipeline is complete. The exported interaction Ridge model serves registry champion v2. Data integrity, training, registration, monitoring, holdout inference, tests, Docker and a local Kubernetes deployment were verified. Public GitHub publication, a hosted Actions result, individual submissions, viva assessment and hidden holdout scoring remain external.

## Measured results

| Measurement | Result |
| --- | --- |
| Raw training integrity | 1,000 rows, official ZIP match before and after processing |
| Reported anomalies | 68 staff values at -1, nine targets with an extra zero, and 150 ownership spellings requiring normalization |
| Additional audit checks | Zero raw nulls, exact duplicate rows, repeated IDs, invalid dates, missing calendar days or negative sales. The audit found no train-only predictor, zone-scale unit mix-up or stuck sensor. |
| Target scale | The flagged cluster started at 114,500 L and reached 278,220 L. The maximum ordinary and repaired target was 35,131 L. |
| Repairs | Preserve all 1,000 training rows. Convert staff sentinels to missing and fit the median in the preprocessing pipeline. Divide flagged labels by 10 and normalize ownership to three categories. |
| Initial split | 820 records from 1 January–24 May for fit and 180 from 25 May–30 June for validation |
| Initial validation MAEs | Median 4,029.22 L, Ridge 1,014.13 L, interaction Ridge 954.51 L, histogram boosting 1,135.55 L |
| Selected model | Interaction Ridge with degree-two terms, fitted on 1,000 rows for v1 and 1,210 rows for v2 |
| v1 MAE over all 300 later rows | 2,065.58 L |
| v1 zone MAEs | Highway 775.81 L, City 804.84 L, Industrial 3,798.05 L |
| Retraining split | 210 early later rows for fit, 90 latest rows for comparison. Both partitions touch 13 August and are disjoint by record ID. |
| Common 90-row check | v1 MAE 2,136.21 L and v2 MAE 1,869.68 L |
| Decision | Promote v2. Relative reduction 12.4765%, compared with the 12% requirement. |
| Holdout | 250 finite and nonnegative predictions in source order with header record_id,prediction |

| Numeric field | PSI |
| --- | ---: |
| highway_distance_km | 0.068550 |
| nearby_pumps | 0.018727 |
| price_rs | 2.760654 |
| trucks_passing | 0.053608 |
| temp_c | 0.036645 |
| staff | 0.033541 |
| litres_per_day (additional target diagnostic) | 1.205776 |

Price is the only predictor with PSI above 0.25. All five other scores are below 0.07. The 0.25 reading is an interpretation aid. The promotion gate uses measured MAE. The category total-variation distances were 0.055 for ownership and 0.017 for zone. There were 16 zero sales labels in the later period, which were retained.

[Full data audit](reports/data_audit.json) · [Full experiment and drift measurements](reports/model_metrics.json) · [Official findings](reports/findings.yaml)

## MLflow release

| Entry | Value |
| --- | --- |
| Backend | sqlite:///mlflow.db using MLflow 3.15.2 |
| Experiments | MP237-Baseline (1), MP237-Initial-Training (2), MP237-Monitoring-Retraining (3) |
| Finished runs | Five. Every run has data_sha256 and an MAE metric. |
| Registered model | mp237-fuel-sales |
| v1 and best run ID | 5f9298d4b2f24eeb8143ff48e7faf9b4 |
| v2 and champion run ID | d602bc6b6b6544529fc4381550240112 |
| Alias | models:/mp237-fuel-sales@champion resolves to v2 |
| Model artifacts | Both MLflow model directories include a signature, synthetic input and environment pins. The joblib export matches v2 predictions. |

The SQLite integrity check passed. Generated artifact URIs are relative to the project root. The MLflow UI and registry API returned HTTP 200 locally. A read-only Linux snapshot containing neither labelled CSV loaded the registry champion and matched all 250 predictions against the exported model.

## Verification matrix

Python commands below use the project virtual environment. Cluster commands use the dedicated kind kubeconfig under .mp237-local on this workstation. [Setup and commands](README.md)

| Requirement | Implementation | Verification command or check | Actual result | Status | Remaining action |
| --- | --- | --- | --- | --- | --- |
| Environment and pins | requirements.txt, README.md | python -m pip install -r requirements.txt; python -m pip check | Installation succeeded in the venv and Linux image. Both dependency checks passed. | PASS | — |
| Original files and DVC | .dvc/, data/raw/ and DVC pointers | Get-FileHash -Algorithm SHA256 data/raw/*.csv; dvc status; byte-for-byte comparison to G024_MP237.zip | All six local CSV copies matched the ZIP. Both tracked data files were up to date. | PASS | — |
| Seven data checks and cleaning | audit.py, cleaning.py, reports/data_audit.json, data/processed/train.csv | python -m src.fuel_sales.audit; python -m src.fuel_sales.pipeline all | Detected three issues and wrote a separate 1,000-row repaired table. | PASS | — |
| Model training and tracking | modeling.py, tracking.py, pipeline.py, mlflow.db, mlruns/ | python -m src.fuel_sales.pipeline all; python -m src.fuel_sales.pipeline verify | Fitted four settings, verified five completed tracking runs and loaded both registered versions. | PASS | — |
| Tests | tests/ | python -m pytest -q | 19 passed on Windows and 19 passed in the raw-data-free Linux checkout. Starlette reported one AnyIO deprecation warning. | PASS | — |
| FastAPI | app/main.py | python -m uvicorn app.main:app --port 18001; python -m src.fuel_sales.smoke http://127.0.0.1:18001 | Health, Swagger, model metadata and prediction passed. Both invalid requests returned 422. Example prediction 11,142.692438774426 L. | PASS | — |
| Structured logs | app/main.py and tests/test_api.py | Docker logs and kubectl logs after a successful prediction | One JSON event per prediction, with timestamp, level, run, version, litres and latency. | PASS | — |
| Docker | Dockerfile and .dockerignore | docker build --tag mp237-api:1.0 .; docker run; python -m src.fuel_sales.smoke | Linux amd64 build and container run passed. The HTTP prediction matched the registry export. | PASS | — |
| Kubernetes | k8s/deployment.yaml and k8s/service.yaml | kubectl apply --dry-run=server --validate=strict -f k8s/, kubectl apply -f k8s/ and kubectl rollout status deployment/mp237-api | Kubernetes v1.37.0 on kind rolled out 2/2 ready replicas. The Service had two endpoints on 8000 and passed HTTP through port 80. | PASS | — |
| Workflow parity | .github/workflows/ci.yml | Parse YAML, run pytest, Docker build and image smoke | Push trigger and install, test, build and smoke commands verified locally. | PASS | — |
| Hosted Actions | .github/workflows/ci.yml | git remote -v and GitHub Actions for the release commit | No remote is configured. The workflow has no hosted result for this workspace. | BLOCKED | Push to the group’s public repository and verify the Actions run. |
| Monitoring and retraining | monitoring.py, pipeline.py, reports/model_metrics.json | python -m src.fuel_sales.pipeline monitor; python -m src.fuel_sales.pipeline verify | Recomputed PSI, zone MAEs and both comparison MAEs. Confirmed v2 cleared the promotion threshold. | PASS | — |
| Official findings | reports/findings.yaml | Parse YAML, compare nested keys against the ZIP template and run python -m src.fuel_sales.pipeline verify | Template intact. Required values verified and nulls confined to details for absent issues. | PASS | — |
| Holdout CSV | predictions/holdout_predictions.csv | python -m src.fuel_sales.pipeline predict; python -m src.fuel_sales.pipeline verify | 250 ordered IDs and finite values validated against the MLflow champion and exported model. | PASS | Faculty evaluates the hidden MAE. |
| Repository scope | .gitattributes, .gitignore, data/raw/ and the release index | git diff --cached --check; git ls-files; check-ignore and local SQLite validation | Protected CSVs, DVC cache, processed data, venv and local Kubernetes credentials are excluded. The official holdout is byte-preserved. | PASS | Confirm publication scope before pushing. |
| Documentation | README.md, PROJECT_CHECKLIST.md, VIVA_GUIDE.md | Review referenced commands and run the actual pipeline, serving and cluster checks | Implementation, findings and run evidence documented. The viva guide includes 40 questions and a demo. | PASS | Each member prepares for their individual viva. |
| Submission | STUDENT_HANDBOOK.md | Open public URL in a private window and individually submit the course form | Remote publication and individual form entries require the group. | BLOCKED | Deadline 29 November 2026 at 11:59 p.m. IST. |

## Release files

- Pipeline and tests in src/fuel_sales/, app/main.py and tests/.
- Configuration and delivery in params.yaml, requirements.txt, Dockerfile, .dockerignore, .github/workflows/ci.yml and k8s/.
- SQLite tracking and release model files in mlflow.db, mlruns/ and models/model.joblib.
- Reports in reports/data_audit.json, reports/model_metrics.json and reports/findings.yaml.
- Submission predictions in [holdout_predictions.csv](predictions/holdout_predictions.csv).
- Setup, marking evidence and demo in [README.md](README.md), [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md) and [VIVA_GUIDE.md](VIVA_GUIDE.md).

## Group actions

1. Confirm the faculty data-sharing scope and connect the group’s public GitHub repository. The handbook’s Git layout includes the supplied holdout and the train/later DVC pointer files. Keep the raw labelled CSVs and local DVC cache private.
2. Push the local release. Confirm the public link opens in a private browser and verify the GitHub Actions result for the commit.
3. Each member reports their own work and genuine contributions and submits the same group URL through the course form before the deadline.

## Viva commands

~~~powershell
$python = ".\.venv\Scripts\python.exe"
.\.venv\Scripts\dvc.exe status
& $python -m src.fuel_sales.audit
& $python -m src.fuel_sales.pipeline all
& $python -m src.fuel_sales.pipeline verify
& $python -m pytest -q
Get-Content reports/findings.yaml
Get-Content predictions/holdout_predictions.csv -TotalCount 4
~~~

Run the following in three separate terminals for MLflow, the local API and the smoke test.

~~~powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m src.fuel_sales.smoke
~~~
