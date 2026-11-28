# Project Architecture

The MP237 project predicts daily fuel station sales in Guwahati.

## Pipeline
1. Raw data versioning using DVC.
2. Data validation and preprocessing.
3. Model training and evaluation.
4. Experiment tracking using MLflow.
5. Model registration and champion selection.
6. Prediction serving using FastAPI.
7. Drift monitoring and retraining.
8. Holdout prediction generation.

Docker, Kubernetes and GitHub Actions support
deployment and continuous integration.