# Прогноз цены Airbnb

Прогноз цены за ночь в GBP по характеристикам жилья Inside Airbnb London.
Данные: `s3://mlops26-course-bucket/prepared/train.csv`, 5724 объявления.
Обработка признаков и RandomForestRegressor объединены в sklearn Pipeline.

## Структура

- `01_training.ipynb`: обучение и метрики.
- `02_pipeline.ipynb`: Pipeline, сохранение и загрузка.
- `src/`: чтение S3, модель, обучение и FastAPI.
- `docker/`: Dockerfile для обучения и API.
- `compose.yaml`: сервисы `train`, `api` и общий volume.
- `examples/predict_request.json`: пример входных данных.

## Настройка

Нужны Python 3.12, uv и Docker Compose. Из корня проекта:

```bash
uv sync --frozen
cp .env.example .env
```

В `.env` заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.
Параметры S3 заданы в шаблоне: `S3_ENDPOINT_URL`, `AWS_DEFAULT_REGION`,
`S3_BUCKET`, `S3_KEY`. Endpoint: `https://storage.yandexcloud.net`.
Ключи в Git не добавляются.

## Запуск

```bash
uv run jupyter lab
uv run python -m src.train
```

Обучение создаёт `models/model.pkl` и `models/metrics.json`.
Для запуска в Docker:

```bash
docker compose up --build
```

`train` читает S3, обучает Pipeline и сохраняет модель в общий volume.
После успешного завершения `train` запускается `api` и загружает модель без обучения.

В другом терминале:

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d @examples/predict_request.json
```

Ответ: `{"predictions": [330.35]}`. Значение может немного отличаться.
Swagger: http://localhost:8000/docs. Остановка: `docker compose down`.

## ДЗ2

`03_mlflow.ipynb`: два запуска, параметры, метрики и сохранённые Pipeline.
Результаты MLflow хранятся в `.local/mlflow/`.

```bash
uv run pytest
uv run streamlit run app.py
```

Streamlit: http://localhost:8501. CSV содержит `prediction`, при наличии ответов `actual`.
Примеры в `examples/predictions_baseline.csv` и `examples/predictions_new.csv`
получены из двух частей test одного снимка.

Workflow `.github/workflows/tests.yml` запускает pytest при push и pull_request.

## Статистика

`04_statistics.ipynb` сравнивает MAE двух моделей из ДЗ2 с помощью парного бутстрэпа
