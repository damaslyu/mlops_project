"""Чтение S3 и подготовка выборок."""

import os
from dataclasses import dataclass
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2
ROOT = Path(__file__).resolve().parents[1]
NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


@dataclass(frozen=True)
class S3Settings:
    """Адрес и параметры CSV"""

    bucket: str
    key: str
    endpoint_url: str
    region_name: str

    @classmethod
    def from_env(cls) -> "S3Settings":
        """Прочитать настройки без вывода ключей."""
        load_dotenv(ROOT / ".env")
        return cls(
            bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
            key=os.getenv("S3_KEY", "prepared/train.csv"),
            endpoint_url=os.getenv(
                "S3_ENDPOINT_URL", "https://storage.yandexcloud.net"
            ),
            region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
        )


def read_s3_csv(settings: S3Settings) -> pd.DataFrame:
    """Прочитать CSV напрямую из S3"""
    client = boto3.client(
        "s3",
        endpoint_url=settings.endpoint_url,
        region_name=settings.region_name,
        config=Config(connect_timeout=10, read_timeout=60, retries={"max_attempts": 2}),
    )
    try:
        response = client.get_object(Bucket=settings.bucket, Key=settings.key)
        with response["Body"] as body:
            data = pd.read_csv(body)
    finally:
        client.close()
    if data.empty:
        raise ValueError("CSV из S3 пуст.")
    return data


def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Проверить структуру и типы"""
    required = ["listing_id", "snapshot_date", *FEATURES, TARGET]
    missing = sorted(set(required) - set(raw.columns))
    if missing:
        raise ValueError(f"Нет колонок: {missing}")
    data = raw.loc[:, required].copy()
    if data.empty:
        raise ValueError("Нет объявлений для обучения.")
    if data["listing_id"].isna().any() or data["listing_id"].duplicated().any():
        raise ValueError("listing_id должен быть заполнен и уникален.")
    data["snapshot_date"] = pd.to_datetime(data["snapshot_date"], errors="raise")
    if data["snapshot_date"].isna().any():
        raise ValueError("Дата снимка не заполнена.")
    for column in [*NUMERIC_FEATURES, TARGET]:
        data[column] = pd.to_numeric(data[column], errors="raise").astype(float)
        if np.isinf(data[column]).any():
            raise ValueError(f"Бесконечное значение: {column}")
    if data[TARGET].isna().any() or (data[TARGET] <= 0).any():
        raise ValueError("Цена должна быть положительным числом.")
    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].astype(object).where(data[column].notna(), np.nan)
    return data


def split_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Разделить уникальные объявления на train/test."""
    return train_test_split(
        data[FEATURES], data[TARGET], test_size=TEST_SIZE, random_state=SEED
    )
