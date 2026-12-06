"""Обучение из S3. Запуск: uv run python -m src.train."""

import json
import os
from pathlib import Path

from sklearn.dummy import DummyRegressor

from src.data import ROOT, S3Settings, prepare_data, read_s3_csv, split_data
from src.pipeline import build_pipeline, evaluate, load_pipeline, save_pipeline


def main() -> None:
    """Прочитать данные, обучить Pipeline и сохранить результаты"""
    settings = S3Settings.from_env()
    data = prepare_data(read_s3_csv(settings))
    X_train, X_test, y_train, y_test = split_data(data)
    baseline = DummyRegressor(strategy="median").fit(X_train, y_train)
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    model_path = Path(os.getenv("MODEL_PATH", str(ROOT / "models" / "model.pkl")))
    save_pipeline(pipeline, model_path)
    restored = load_pipeline(model_path)
    if not (predictions == restored.predict(X_test)).all():
        raise ValueError("Предсказания после загрузки не совпали.")
    metrics = {
        "rows": len(data),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "snapshot_dates": sorted(
            data["snapshot_date"].dt.strftime("%Y-%m-%d").unique()
        ),
        "baseline": evaluate(y_test, baseline.predict(X_test)),
        "model": evaluate(y_test, predictions),
    }
    metrics_path = model_path.parent / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
