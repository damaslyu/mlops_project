"""Проверка Pipeline"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import FEATURES, NUMERIC_FEATURES
from src.pipeline import build_pipeline, load_pipeline, save_pipeline


def test_pipeline_handles_missing_and_unknown_values(
    fitted_pipeline: Pipeline, prepared_data: pd.DataFrame
) -> None:
    features = prepared_data[FEATURES].head(3).copy()
    features["bathrooms"] = np.nan
    features["property_type"] = "Unknown property"
    transformer = fitted_pipeline.named_steps["preprocessing"]
    shape_before = transformer.transform(prepared_data[FEATURES].head(3)).shape

    transformed = transformer.transform(features)
    prediction = fitted_pipeline.predict(features)

    assert transformed.shape == shape_before
    assert prediction.shape == (3,)
    assert np.isfinite(prediction).all()
    assert (prediction > 0).all()


def test_preprocessing_uses_only_training_statistics(
    prepared_data: pd.DataFrame,
) -> None:
    train = prepared_data.iloc[:16]
    test = prepared_data.iloc[16:][FEATURES].copy()
    pipeline = build_pipeline().set_params(
        regressor__regressor__n_estimators=5,
        regressor__regressor__max_depth=3,
    )
    pipeline.fit(train[FEATURES], train["price"])
    preprocessing = pipeline.named_steps["preprocessing"]
    imputer = preprocessing.named_transformers_["numeric"].named_steps["imputer"]
    statistics = imputer.statistics_.copy()
    expected = train[NUMERIC_FEATURES].median().to_numpy()
    test["bathrooms"] = 1000.0

    pipeline.predict(test)

    np.testing.assert_array_equal(imputer.statistics_, statistics)
    np.testing.assert_allclose(statistics, expected)


def test_pickle_roundtrip_preserves_predictions(
    fitted_pipeline: Pipeline, prepared_data: pd.DataFrame, tmp_path: Path
) -> None:
    features = prepared_data[FEATURES]
    path = tmp_path / "models" / "model.pkl"
    before = fitted_pipeline.predict(features)

    save_pipeline(fitted_pipeline, path)
    restored = load_pipeline(path)

    assert isinstance(restored, Pipeline)
    assert path.is_file()
    assert not path.with_suffix(".tmp").exists()
    np.testing.assert_array_equal(before, restored.predict(features))
