"""Данные для тестов"""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.data import FEATURES, prepare_data
from src.pipeline import build_pipeline


@pytest.fixture(autouse=True)
def block_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Запретить реальные обращения к S3"""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("В тестах нужен mock S3.")

    monkeypatch.setattr("src.data.boto3.client", fail)


@pytest.fixture
def raw_data() -> pd.DataFrame:
    """Создать небольшую выборку"""
    rows = []
    for i in range(24):
        rows.append(
            {
                "listing_id": i + 1,
                "snapshot_date": "2026-03-21",
                "latitude": 51.45 + i * 0.002,
                "longitude": -0.15 + i * 0.001,
                "accommodates": i % 4 + 1,
                "bathrooms": np.nan if i % 5 == 0 else float(i % 2 + 1),
                "bedrooms": float(i % 3 + 1),
                "beds": np.nan if i % 7 == 0 else float(i % 3 + 1),
                "minimum_nights": float(i % 4 + 1),
                "neighbourhood_cleansed": "Westminster" if i % 2 else "Camden",
                "property_type": "Entire rental unit" if i % 2 else "Private room",
                "room_type": "Entire home/apt" if i % 2 else "Private room",
                "price": float(80 + i * 15),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def prepared_data(raw_data: pd.DataFrame) -> pd.DataFrame:
    """Проверить тестовую выборку"""
    return prepare_data(raw_data)


@pytest.fixture
def fitted_pipeline(prepared_data: pd.DataFrame) -> Pipeline:
    """Обучить небольшую модель"""
    pipeline = build_pipeline()
    pipeline.set_params(
        regressor__regressor__n_estimators=5,
        regressor__regressor__max_depth=3,
        regressor__regressor__min_samples_leaf=1,
    )
    pipeline.fit(prepared_data[FEATURES], prepared_data["price"])
    return pipeline
