# G024 MP237 viva guide

The federation needs a daily fuel volume estimate so it can order two days ahead. Each input record describes a station’s operating conditions. The model predicts litres sold for that day and the business measures how many litres it misses by on average.

## End-to-end workflow

~~~mermaid
flowchart LR
    Raw["Jan–Jun raw training data"] --> Audit["Audit and clean"]
    Audit --> Train["Compare four settings and fit v1"]
    Train --> Registry["MLflow registry"]
    Later["Jul–Aug labelled data"] --> Monitor["PSI and zone MAE"]
    Train --> Monitor
    Monitor --> Gate["Retrain on first 210 and check on last 90"]
    Gate --> Registry
    Registry --> Holdout["Predict 250 September rows"]
    Registry --> Service["Export champion for FastAPI"]
    Service --> Docker["Build Docker image"]
    Docker --> K8s["Run two Kubernetes replicas"]
~~~

DVC records the identities of the unchanged training and later files. The pipeline repairs a separate training table, selects a v1 model using chronological training data, logs its experiments in MLflow, and evaluates drift after later labels arrive. MLflow assigns the champion alias after the common-check comparison. An exported artifact lets the API serve the champion in Docker and Kubernetes.

## What the source files do

| File | Role |
| --- | --- |
| src/fuel_sales/inputs.py | Loads YAML, validates CSV columns and dates, preserves ID text and hashes original bytes |
| src/fuel_sales/audit.py | Runs the seven handbook checks and prints numeric, category, date and schema evidence |
| src/fuel_sales/cleaning.py | Converts the staff sentinel to missing, repairs the extra-zero targets and standardizes ownership |
| src/fuel_sales/modeling.py | Builds scikit-learn pipelines, fits candidates, takes chronological splits and measures MAE |
| src/fuel_sales/monitoring.py | Calculates PSI, zone MAE, category shifts and the promotion decision |
| src/fuel_sales/tracking.py | Keeps MLflow’s local artifact paths portable with the SQLite snapshot |
| src/fuel_sales/pipeline.py | Runs training, registry registration, retraining, champion export and release verification |
| src/fuel_sales/reporting.py | Writes evidence and preserves the official findings template fields |
| src/fuel_sales/smoke.py | Exercises a live API and checks its prediction and model metadata against the export |
| app/main.py | Loads the fitted model at startup, validates requests and logs predictions to stdout |
| tests/ | Tests data repairs, input validation, repeatable splitting, model inference, drift, promotion and the FastAPI contract |
| .github/workflows/ci.yml | Installs dependencies, runs pytest, builds the image and runs an HTTP smoke test on each push |
| k8s/deployment.yaml and k8s/service.yaml | Declare the two pods, container image, health probes and Service mapping |

## Evidence to explain

- Staff was recorded as -1 in 68 training rows. The cleaner maps those values to missing. The pipeline learns the median from the fit partition, so it can supply a value without borrowing information from validation.
- Nine targets sat between 114,500 and 278,220 litres. The biggest ordinary target was 35,131 litres. Dividing the separated tail by 10 brought it into the observed range.
- Ownership appeared in 18 spellings for three real categories. Applying case, whitespace and abbreviation rules changed 150 rows. The cleaner retains all 1,000 original records in order.
- The audit found zero exact duplicates, zero duplicate IDs, no train-only predictor, no zone-scale unit mix-up and no sensor run longer than one day. It also found zero raw missing cells, invalid dates or uncovered calendar days in January–June and zero negative target values.
- Interaction Ridge had the lowest initial validation MAE at 954.51 L. The median baseline scored 4,029.22 L, linear Ridge scored 1,014.13 L and histogram gradient boosting scored 1,135.55 L.
- Price moved the most. Its training mean was ₹99.94, its later mean was ₹109.74 and its PSI was 2.7607. Target PSI was 1.2058. The two category total-variation distances were 0.055 for ownership and 0.017 for zone.
- v1’s MAE over the 300 later rows was 2,065.58 L. By zone it was 775.81 L for Highway, 804.84 L for City and 3,798.05 L for Industrial.
- On the same latest 90 rows, v1 scored 2,136.21 L and v2 scored 1,869.68 L. The 12.48% relative reduction cleared the 12% gate, and registry v2 became champion.
- September has 250 ordered predictions. The assignment evaluator owns the hidden labels and scores their MAE.

## Questions and short answers

| Question | Answer |
| --- | --- |
| 1. What is the business problem? | Estimate litres sold per station per day for two-day-ahead tanker planning. |
| 2. Why is it regression? | Litres are a numerical outcome. |
| 3. Why MAE? | It reports the average absolute error in the original unit, litres. |
| 4. How is MAE calculated? | Take the absolute difference between each prediction and label, then average. |
| 5. Which predictors does the model use? | Highway distance, nearby pumps, price, truck count, temperature, staff, ownership and zone. |
| 6. Do you use the record ID or date as predictors? | They support record alignment and splitting. The service contract supplies eight separate predictor fields. |
| 7. How do you check for target leakage? | Compare training predictors with the holdout header, inspect candidate extra fields for target agreement, and fit on an explicit feature list. |
| 8. What are the three detected data errors? | A staff sentinel, extra zeros in nine sales labels, and ownership spellings. |
| 9. Why use a train-time median for staff? | Missing staff values can be retained and the median is robust to extreme values. |
| 10. What distinguishes a label typo from a large sale? | A separated upper-tail group has a greater-than-threefold gap and division by ten brings the flagged values back within the ordinary range. |
| 11. How do you detect duplicate records? | Count extra rows with pandas duplicated() and check record IDs separately. |
| 12. How do you compare units across zones? | Inspect per-zone minimum, mean and maximum and look for corroborating mean and maximum ratios near exact conversion factors. |
| 13. What is a stuck-sensor run? | Consecutive days where every row reports the same value for a feature. The audit flags runs of at least 14 days. |
| 14. Why split v1 chronologically? | In operation the future follows the training period, and grouping a date on one side avoids mixing the same day across partitions. |
| 15. How do you encode categories? | One-hot encode the canonical ownership and zone values inside the fitted pipeline. |
| 16. What is an interaction feature? | A product of transformed features that lets one predictor’s effect vary with another feature or category. |
| 17. Why apply Ridge regularization? | It limits coefficient size, which is useful when polynomial terms are numerous and correlated. |
| 18. What was the baseline? | Predict the median training volume for every request. |
| 19. What picked the winner? | The smallest MAE on the common 25 May–30 June validation window. |
| 20. What happens after the v1 setting wins? | Refit that setting on all repaired training rows and register the resulting model as v1. |
| 21. What does DVC store in Git? | Small pointers with the expected MD5 and file size, alongside the DVC configuration. |
| 22. Where is SHA-256 used? | To fingerprint every original CSV and tie every MLflow run to the original training file. |
| 23. What does MLflow track? | Experiment and run identifiers, model settings, metrics, signatures, input examples and registry entries. |
| 24. What is the champion alias? | The registry name that resolves to the model approved by the promotion rule. |
| 25. How do the API and registry predictions agree? | The export loads the alias from MLflow, stores that fitted pipeline in joblib and verifies prediction parity. |
| 26. What happens when price is 150.01 or staff is 1.49? | Pydantic rejects the request with HTTP 422 before inference. |
| 27. What is in a prediction log? | One UTC JSON event with model metadata, the predicted litres and request latency. |
| 28. Why use Docker? | It packages the API, champion and pinned Python dependencies for repeatable serving. |
| 29. What does GitHub Actions check? | Dependency consistency, pytest, image build, and the container’s health, inference and validation behavior. |
| 30. How does the Kubernetes Service route traffic? | Its selector matches the API pods, and Service port 80 forwards to container port 8000. |
| 31. What do the two probes do? | Readiness controls traffic eligibility. Liveness checks whether Kubernetes should restart the container and has a longer initial delay. |
| 32. What does PSI measure? | How much a feature’s distribution shifts between the reference and later populations. |
| 33. Why use open-ended PSI bins? | They include later prices outside the original reference range. Half-count smoothing allows empty bins to contribute a finite value. |
| 34. Which feature and zone needed the most attention? | Price had the highest PSI. Industrial had the largest v1 MAE on later labels. |
| 35. How is later.csv split? | Stable sort by date, use the first 210 records for the v2 fit and the last 90 as the common check. |
| 36. What is the promotion formula? | (MAE v1 minus MAE v2) divided by MAE v1 must be at least 0.12. |
| 37. What if the relative improvement were 11.99%? | v1 would retain champion and v2 would remain recorded as a retrained candidate. |
| 38. How is the holdout CSV validated? | Check its two-column schema, unique IDs, original order, row count, finite predictions and exact model provenance. |
| 39. Does price drift prove price caused the decline? | PSI measures distribution changes. Establishing causation would require a separate study. |
| 40. What did v2 improve? | Its aggregate MAE over the common later check improved by 266.52 L. The measured v1 zone gap still deserves monitoring. |

## Demonstration sequence

1. Open PROBLEM.md and name the target, metric and two request limits. Show the DVC pointers and run the data audit.
2. Run the pipeline and its verification. Open MLflow and show experiments 1–3, v1 and v2, and the champion alias.
3. Run pytest. Open the API and use the HTTP smoke check. Point out the valid prediction, both 422 responses and the prediction log.
4. Show the six PSI values, Industrial’s v1 error, the 210/90 split, the 12% gate and the ordered holdout CSV.
5. If the viva environment has Docker or kind, run the deployed-service smoke test from the README and show the two ready replicas.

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

Run these in separate terminals from the repository root. [MLflow UI](http://127.0.0.1:5000) and [Swagger documentation](http://127.0.0.1:8000/docs)

~~~powershell
.\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000 --workers 1
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
.\.venv\Scripts\python.exe -m src.fuel_sales.smoke
~~~
