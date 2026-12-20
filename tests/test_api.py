"""Проверка API без Docker"""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from src.api import app
from src.data import FEATURES
from src.pipeline import save_pipeline


@pytest.fixture
def model_path(fitted_pipeline: Pipeline, tmp_path: Path) -> Path:
    """Сохранить небольшую модель"""
    path = tmp_path / "model.pkl"
    save_pipeline(fitted_pipeline, path)
    return path


def test_predict_loads_model_without_training(
    model_path: Path,
    fitted_pipeline: Pipeline,
    prepared_data: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    features = prepared_data[FEATURES].head(2).copy()
    features["property_type"] = "Unknown property"
    features["bathrooms"] = np.nan
    instances = features.astype(object).where(features.notna(), None).to_dict("records")
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    fit = Mock(side_effect=AssertionError("API не должен обучать модель."))
    monkeypatch.setattr(Pipeline, "fit", fit)

    with TestClient(app) as client:
        health = client.get("/health")
        response = client.post("/predict", json={"instances": instances})

    assert health.status_code == 200
    assert health.json() == {"status": "ready"}
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == len(instances)
    assert np.isfinite(predictions).all()
    np.testing.assert_array_equal(predictions, fitted_pipeline.predict(features))
    fit.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        {"instances": []},
        {"instances": [{}]},
        {"instances": [], "extra": True},
    ],
)
def test_predict_rejects_invalid_payload(
    model_path: Path, monkeypatch: pytest.MonkeyPatch, invalid: dict
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        response = client.post("/predict", json=invalid)

    assert response.status_code == 422


def test_predict_rejects_invalid_feature(
    model_path: Path,
    prepared_data: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    instance = prepared_data[FEATURES].iloc[1].to_dict()
    instance["latitude"] = 91
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        response = client.post("/predict", json={"instances": [instance]})

    assert response.status_code == 422


def test_api_requires_saved_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))

    with pytest.raises(FileNotFoundError), TestClient(app):
        pass
