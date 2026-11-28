"""Build and evaluate models against the eight service features."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

from .cleaning import model_features
from .inputs import CATEGORICAL, NUMERIC, TARGET


CANDIDATES = ("median", "ridge", "interaction_ridge", "hist_gradient_boosting")


def build_model(candidate: str, settings: dict) -> Pipeline:
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    preprocess = ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC)),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
        ]
    )
    regressors = {
        "median": DummyRegressor(strategy="median"),
        "ridge": Ridge(alpha=settings["ridge_alpha"]),
        "interaction_ridge": Ridge(alpha=settings["interaction_ridge_alpha"]),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=settings["boosting_iterations"],
            max_leaf_nodes=15,
            loss="absolute_error",
            early_stopping=False,
            random_state=settings["random_seed"],
        ),
    }
    interactions = PolynomialFeatures(degree=2, include_bias=False) if candidate == "interaction_ridge" else "passthrough"
    nonnegative_target = FunctionTransformer(
        func=np.copy, inverse_func=np.clip, inv_kw_args={"a_min": 0, "a_max": None}, check_inverse=False
    )
    regressor = TransformedTargetRegressor(regressor=regressors[candidate], transformer=nonnegative_target,
                                           check_inverse=False)
    return Pipeline([("features", preprocess), ("interactions", interactions), ("regressor", regressor)])


def fit_model(candidate: str, settings: dict, frame: pd.DataFrame) -> Pipeline:
    if not frame[TARGET].notna().all() or not np.isfinite(frame[TARGET]).all() or frame[TARGET].lt(0).any():
        raise ValueError("Training labels must be finite, nonnegative volumes")
    return build_model(candidate, settings).fit(model_features(frame), frame[TARGET])


def mae(model: Pipeline, frame: pd.DataFrame) -> float:
    return float(mean_absolute_error(frame[TARGET], model.predict(model_features(frame))))


def initial_split(frame: pd.DataFrame, validation_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one")
    dates = pd.Index(frame["date"].unique()).sort_values()
    cutoff_position = int(len(dates) * (1 - validation_fraction))
    if cutoff_position == 0 or cutoff_position == len(dates):
        raise ValueError("At least one distinct date is required in each partition")
    cutoff = dates[cutoff_position]
    ordered = frame.sort_values("date", kind="stable")
    return ordered.loc[ordered["date"].lt(cutoff)], ordered.loc[ordered["date"].ge(cutoff)]
