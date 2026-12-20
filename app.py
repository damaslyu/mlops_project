"""Анализ прогнозов"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predictions import (
    prediction_distribution,
    prediction_quantiles,
    prediction_summary,
    read_predictions,
)

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Загрузить выборки и показать статистики"""
    st.set_page_config(page_title="Прогноз цены Airbnb", layout="wide")
    st.title("Прогноз цены Airbnb")
    st.caption("Цены в GBP. В csv нужна колонка prediction. actual необязательна")
    example_data = st.checkbox("Пример данных", value=True, key="example_data")
    if example_data:
        baseline_source = ROOT / "examples" / "predictions_baseline.csv"
        current_source = ROOT / "examples" / "predictions_new.csv"
    else:
        baseline_source = st.file_uploader(
            "Базовая выборка", type="csv", key="baseline_csv"
        )
        current_source = st.file_uploader(
            "Новая выборка", type="csv", key="current_csv"
        )
    if baseline_source is None:
        st.info("Загрузите базовую выборку.")
        return
    samples: dict[str, pd.DataFrame] = {}
    try:
        samples["Базовая"] = read_predictions(baseline_source)
        if current_source is not None:
            samples["Новая"] = read_predictions(current_source)
    except (ValueError, OSError) as error:
        st.error(str(error))
        return
    summary = prediction_summary(samples)
    columns = st.columns(len(samples))
    for column, (name, sample) in zip(columns, samples.items(), strict=True):
        column.metric(f"Объекты: {name.lower()}", len(sample))
    st.subheader("Статистики")
    st.dataframe(summary.round(2), width="stretch")
    st.subheader("Распределение прогнозов")
    st.bar_chart(prediction_distribution(samples), x_label="Цена, GBP", y_label="Доля")
    st.subheader("Квантили прогнозов")
    st.line_chart(
        prediction_quantiles(samples), x_label="Квантиль, %", y_label="Цена, GBP"
    )
    st.caption("Сравнение распределений не является проверкой качества модели.")
    if current_source is None:
        st.info("Загрузите новую выборку для сравнения.")


if __name__ == "__main__":
    main()
