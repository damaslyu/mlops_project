"""Анализ прогнозов из csv"""

from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd


def read_predictions(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Прочитать csv"""
    if not isinstance(source, (str, Path)):
        source.seek(0)
    predictions = pd.read_csv(source)
    if predictions.empty or "prediction" not in predictions:
        raise ValueError("Нужен непустой csv с колонкой prediction")
    for column in ["prediction", "actual"]:
        if column in predictions:
            prices = pd.to_numeric(predictions[column], errors="raise").astype(float)
            if not np.isfinite(prices).all():
                raise ValueError(f"В колонке {column} нужны числа без пропусков")
            predictions[column] = prices
    return predictions


def prediction_summary(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Посчитать статистики"""
    summaries = {}
    for name, sample in samples.items():
        prediction = sample["prediction"]
        summary = {
            "Объекты": len(sample),
            "Среднее": prediction.mean(),
            "Медиана": prediction.median(),
            "Квантиль 25%": prediction.quantile(0.25),
            "Квантиль 75%": prediction.quantile(0.75),
        }
        if "actual" in sample:
            error = prediction - sample["actual"]
            summary["MAE"] = error.abs().mean()
            summary["RMSE"] = np.sqrt(np.square(error).mean())
        summaries[name] = summary
    return pd.DataFrame.from_dict(summaries, orient="index")


def prediction_distribution(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Сравнить распределения"""
    combined = pd.concat([sample["prediction"] for sample in samples.values()])
    bins = np.histogram_bin_edges(combined.to_numpy(), bins=20)
    centres = (bins[:-1] + bins[1:]) / 2
    distribution = {}
    for name, sample in samples.items():
        counts, _ = np.histogram(sample["prediction"], bins=bins)
        distribution[name] = counts / len(sample)
    return pd.DataFrame(distribution, index=pd.Index(centres, name="Цена, GBP"))


def prediction_quantiles(samples: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Сравнить квантили"""
    quantiles = np.linspace(0, 1, 21)
    values = {
        name: sample["prediction"].quantile(quantiles).to_numpy()
        for name, sample in samples.items()
    }
    return pd.DataFrame(values, index=pd.Index(quantiles * 100, name="Квантиль, %"))
