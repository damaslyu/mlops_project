"""Метрики модели."""

import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data import SEED as SEED


def evaluate(y_true: pd.Series, y_pred: ArrayLike) -> dict[str, float]:
    """Посчитать MAE и RMSE в GBP, R2 без единиц измерения"""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
