"""API прогноза цены. Запуск: python -m uvicorn src.api:app."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.pipeline import load_pipeline


class InputModel(BaseModel):
    """Общие правила проверки JSON"""

    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, str_strip_whitespace=True
    )


class Listing(InputModel):
    """Признаки одного объявления"""

    latitude: Annotated[float, Field(ge=-90, le=90)]
    longitude: Annotated[float, Field(ge=-180, le=180)]
    accommodates: Annotated[int, Field(gt=0)]
    bathrooms: Annotated[float | None, Field(ge=0)]
    bedrooms: Annotated[float | None, Field(ge=0)]
    beds: Annotated[float | None, Field(ge=0)]
    minimum_nights: Annotated[float, Field(gt=0)]
    neighbourhood_cleansed: Annotated[str, Field(min_length=1)]
    property_type: Annotated[str, Field(min_length=1)]
    room_type: Annotated[str, Field(min_length=1)]


class PredictionRequest(InputModel):
    """Пакет объявлений"""

    instances: Annotated[list[Listing], Field(min_length=1, max_length=1000)]


class PredictionResponse(BaseModel):
    """Цены в GBP в порядке входных строк"""

    predictions: list[float]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Загрузить готовый Pipeline"""
    model_path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    app.state.pipeline = load_pipeline(model_path)
    yield
    del app.state.pipeline


app = FastAPI(title="Airbnb price prediction", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Подтвердить готовность API"""
    return {"status": "ready"}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    """Применить Pipeline к исходным признакам без обучения"""
    rows = [
        {
            name: np.nan if value is None else value
            for name, value in listing.model_dump().items()
        }
        for listing in payload.instances
    ]
    features = pd.DataFrame(rows)
    predictions = request.app.state.pipeline.predict(features)
    return PredictionResponse(predictions=predictions.tolist())
