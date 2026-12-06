# Прогноз цены Airbnb

Прогноз цены за ночь в GBP по характеристикам жилья Inside Airbnb London.
Данные: `s3://mlops26-course-bucket/prepared/train.csv`, 5724 объявления.
Обработка признаков и RandomForestRegressor объединены в sklearn Pipeline.

## Структура

- `01_training.ipynb`: обучение и метрики.
- `02_pipeline.ipynb`: Pipeline, сохранение и загрузка.
- `src/`: чтение S3, модель и обучение.
- `docker/train.Dockerfile`: контейнер обучения.
- `compose.yaml`: сервис `train` и volume модели.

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

Остановка: `docker compose down`.
