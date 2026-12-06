# Прогноз цены Airbnb

Прогноз цены за ночь в GBP по характеристикам жилья Inside Airbnb London.
Данные: `s3://mlops26-course-bucket/prepared/train.csv`, 5724 объявления.
Модель: RandomForestRegressor.

## Структура

- `01_training.ipynb`: обучение и метрики.
- `src/`: чтение S3 и расчёт метрик.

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
```

Обучение и метрики: `01_training.ipynb`.
