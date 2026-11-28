# Data Engineering and Preprocessing

## 1. Overview

The data engineering component of MP237 – Fuel Station Daily Sales (Guwahati) focuses on dataset versioning, data quality assessment, preprocessing, validation, and reproducibility.

The objective is to ensure that reliable and consistent data is supplied to the machine learning pipeline without modifying the original datasets.

## 2. Dataset Description

The project uses three datasets:

| Dataset | Purpose |
|---|---|
| train.csv | Initial model training and evaluation |
| later.csv | Drift monitoring and model retraining |
| holdout_features.csv | Final prediction generation |

The original datasets are preserved to maintain data integrity and reproducibility.

## 3. Data Quality Investigation

The dataset audit identified the following data quality issues:

| Data Quality Issue | Affected Records | Required Treatment |
|---|---:|---|
| Staff sentinel values | 68 | Handle invalid sentinel values appropriately |
| Incorrect sales targets | 9 | Correct targets containing an extra zero |
| Inconsistent ownership categories | 150 | Normalize ownership categories |

These issues can negatively affect model performance and must be addressed before training.

## 4. Data Cleaning Pipeline

The preprocessing pipeline is responsible for:

- Identifying invalid staff values.
- Correcting erroneous sales targets.
- Standardizing ownership categories.
- Validating input data.
- Maintaining consistent preprocessing between training and inference.
- Preserving the original raw datasets.

The cleaning process is implemented programmatically to ensure consistency and reproducibility.

## 5. Data Version Control (DVC)

DVC is used to manage dataset versions independently of the source code.

Its benefits include:

- Reproducible machine learning experiments.
- Dataset integrity verification.
- Separation of data and source code versioning.
- Consistent dataset versions across development environments.
- Reduced Git repository storage requirements.

The original CSV file hashes were verified against the supplied assignment ZIP.

## 6. Source Files

| File | Responsibility |
|---|---|
| src/fuel_sales/audit.py | Data quality investigation |
| src/fuel_sales/cleaning.py | Data cleaning and preprocessing |
| src/fuel_sales/inputs.py | Input handling and validation |
| .dvc/config | DVC configuration |
| .dvcignore | DVC exclusion rules |
| data/raw/train.csv.dvc | Training dataset tracking |
| data/raw/later.csv.dvc | Later dataset tracking |
| tests/test_cleaning.py | Data cleaning tests |
| tests/test_pipeline.py | Pipeline integration tests |
| .github/workflows/ci.yml | Automated continuous integration |

## 7. Automated Testing

Pytest is used to verify the correctness and reliability of the preprocessing and machine learning pipeline.

Testing helps identify:

- Incorrect preprocessing results.
- Invalid input handling.
- Unexpected pipeline behaviour.
- Regression issues introduced by code changes.

The previously verified complete project passed all 19 automated tests on Windows and in a clean Linux environment.

## 8. Verification Commands

Check DVC status:

```bash
dvc status
```

Run the dataset audit:

```bash
python -m src.fuel_sales.audit
```

Execute automated tests:

```bash
python -m pytest -q
```

Execute the complete pipeline:

```bash
python -m src.fuel_sales.pipeline all
```

Verify generated artifacts:

```bash
python -m src.fuel_sales.pipeline verify
```

## 9. Continuous Integration

GitHub Actions provides automated verification of the project whenever relevant changes are introduced into the repository.

The hosted workflow must be verified after all project modules have been integrated.

## 10. Conclusion

The data engineering pipeline provides a reproducible foundation for model training, experiment tracking, deployment, drift monitoring, and retraining.

By identifying data quality issues, applying consistent preprocessing, versioning datasets, and using automated tests, the project aims to maintain reliable machine learning operations throughout the model lifecycle.
