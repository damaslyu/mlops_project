"""Обработка признаков, модель и сохранение Pipeline."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED


def build_pipeline() -> Pipeline:
    """Собрать обработку и модель с фиксированными параметрами"""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )
    regressor = TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=3,
            max_features=0.8,
            random_state=SEED,
            n_jobs=1,
        ),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocessing", preprocessing), ("regressor", regressor)])


def evaluate(y_true: pd.Series, y_pred: ArrayLike) -> dict[str, float]:
    """Посчитать MAE и RMSE в GBP, R2 без единиц измерения"""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    """сохранить Pipeline через pickle"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    with temporary_path.open("wb") as file:
        pickle.dump(pipeline, file, protocol=pickle.HIGHEST_PROTOCOL)
    temporary_path.replace(path)


def load_pipeline(path: Path) -> Pipeline:
    """Загрузить Pipeline"""
    with path.open("rb") as file:
        pipeline = pickle.load(file)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("В файле должен находиться sklearn Pipeline.")
    return pipeline
