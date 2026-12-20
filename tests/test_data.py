"""Проверка чтения и подготовки данных"""

from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

from src.data import (
    FEATURES,
    NUMERIC_FEATURES,
    S3Settings,
    prepare_data,
    read_s3_csv,
    split_data,
)


@pytest.fixture
def settings() -> S3Settings:
    """Параметры mock S3"""
    return S3Settings("test-bucket", "train.csv", "https://s3.invalid", "test-region")


def test_read_s3_csv(
    raw_data: pd.DataFrame, settings: S3Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = BytesIO(raw_data.to_csv(index=False).encode())
    client = Mock()
    client.get_object.return_value = {"Body": body}
    factory = Mock(return_value=client)
    monkeypatch.setattr("src.data.boto3.client", factory)

    result = read_s3_csv(settings)

    pd.testing.assert_frame_equal(result, raw_data)
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="train.csv")
    client.close.assert_called_once()
    assert body.closed
    assert factory.call_args.args == ("s3",)
    assert factory.call_args.kwargs["endpoint_url"] == settings.endpoint_url


def test_read_s3_closes_client_on_error(
    settings: S3Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = Mock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "Denied"}}, "GetObject"
    )
    monkeypatch.setattr("src.data.boto3.client", Mock(return_value=client))

    with pytest.raises(ClientError):
        read_s3_csv(settings)

    client.close.assert_called_once()


def test_read_s3_rejects_empty_csv(
    settings: S3Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = Mock()
    client.get_object.return_value = {"Body": BytesIO(b"listing_id,price\n")}
    monkeypatch.setattr("src.data.boto3.client", Mock(return_value=client))

    with pytest.raises(ValueError, match="пуст"):
        read_s3_csv(settings)

    client.close.assert_called_once()


def test_prepare_data_preserves_rows_and_missing_values(raw_data: pd.DataFrame) -> None:
    original = raw_data.copy(deep=True)
    result = prepare_data(raw_data)

    assert len(result) == len(raw_data)
    assert result["listing_id"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(result["snapshot_date"])
    assert result["bathrooms"].isna().sum() == raw_data["bathrooms"].isna().sum()
    assert all(pd.api.types.is_float_dtype(result[name]) for name in NUMERIC_FEATURES)
    pd.testing.assert_frame_equal(raw_data, original)


def test_prepare_data_rejects_missing_column(raw_data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Нет колонок"):
        prepare_data(raw_data.drop(columns="price"))


def test_prepare_data_rejects_repeated_id(raw_data: pd.DataFrame) -> None:
    raw_data.loc[1, "listing_id"] = raw_data.loc[0, "listing_id"]

    with pytest.raises(ValueError, match="уникален"):
        prepare_data(raw_data)


@pytest.mark.parametrize("price", [0, -1, np.nan, np.inf])
def test_prepare_data_rejects_invalid_price(
    raw_data: pd.DataFrame, price: float
) -> None:
    raw_data.loc[0, "price"] = price

    with pytest.raises(ValueError):
        prepare_data(raw_data)


def test_split_is_disjoint_and_reproducible(prepared_data: pd.DataFrame) -> None:
    first = split_data(prepared_data)
    second = split_data(prepared_data)
    X_train, X_test, y_train, y_test = first

    assert X_train.index.intersection(X_test.index).empty
    assert len(X_train) + len(X_test) == len(prepared_data)
    assert X_train.columns.tolist() == FEATURES
    assert y_train.index.equals(X_train.index)
    assert y_test.index.equals(X_test.index)
    for actual, expected in zip(first, second, strict=True):
        if isinstance(actual, pd.DataFrame):
            pd.testing.assert_frame_equal(actual, expected)
        else:
            pd.testing.assert_series_equal(actual, expected)
