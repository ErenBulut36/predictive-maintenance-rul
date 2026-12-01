"""Kestirimci Bakım ve RUL Tahmin Sistemi — FastAPI REST API."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from src.config import COLUMN_NAMES, ID_COL
from src.data_loader import parse_uploaded_sensor_file
from src.inference import RULPredictor

app = FastAPI(
    title="Turbofan Kestirimci Bakım (RUL) & XAI API",
    description=(
        "NASA C-MAPSS sensör zaman serilerinden Kalan Faydalı Ömür (RUL) tahmini, "
        "risk uyarısı ve SHAP tabanlı kök neden analizi sunan REST servisi."
    ),
    version="1.0.0",
)


@lru_cache(maxsize=1)
def get_predictor() -> RULPredictor:
    return RULPredictor()


class SensorRecord(BaseModel):
    cycle: int = Field(..., ge=1, description="Motor çalışma döngüsü")
    op_setting_1: float = 0.0
    op_setting_2: float = 0.0
    op_setting_3: float = 100.0
    s1: float = 518.67
    s2: float
    s3: float
    s4: float
    s5: float = 14.62
    s6: float = 21.61
    s7: float
    s8: float
    s9: float
    s10: float = 1.30
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s16: float = 0.03
    s17: float
    s18: float = 2388.0
    s19: float = 100.0
    s20: float
    s21: float


class PredictRequest(BaseModel):
    unit_id: int = Field(default=1, ge=1)
    model_key: Optional[str] = Field(
        default=None,
        description="Seçenekler: ridge, random_forest, lightgbm, xgboost, cnn1d, bilstm (boşsa en iyi model)",
    )
    include_shap: bool = True
    target_cycle: Optional[int] = None
    records: List[SensorRecord] = Field(..., min_length=1)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    predictor = get_predictor()
    return {
        "status": "ok",
        "best_overall_model": predictor.best_overall_key,
        "best_tree_xai_model": predictor.best_tree_key,
        "best_deep_model": predictor.best_deep_key,
        "num_engineered_features": len(predictor.feature_cols),
    }


@app.get("/models")
def list_models() -> Dict[str, Any]:
    predictor = get_predictor()
    return {
        "best_overall_rmse": predictor.comparison["best_overall_rmse"],
        "best_overall_nasa": predictor.comparison["best_overall_nasa"],
        "models": predictor.available_models(),
    }


@app.post("/predict")
def predict_rul(payload: PredictRequest) -> Dict[str, Any]:
    predictor = get_predictor()
    rows = []
    for rec in payload.records:
        d = rec.model_dump()
        d[ID_COL] = payload.unit_id
        rows.append(d)

    df = pd.DataFrame(rows)[COLUMN_NAMES]
    try:
        return predictor.predict_engine(
            df,
            model_key=payload.model_key,
            include_shap=payload.include_shap,
            target_cycle=payload.target_cycle,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/file")
async def predict_rul_from_file(
    file: UploadFile = File(...),
    unit_id: Optional[int] = Query(default=None, description="Birden fazla motor varsa seçilecek unit_id"),
    model_key: Optional[str] = Query(default=None),
    include_shap: bool = Query(default=True),
) -> Dict[str, Any]:
    predictor = get_predictor()
    raw_bytes = await file.read()
    try:
        df = parse_uploaded_sensor_file(raw_bytes)
        available_units = sorted(df[ID_COL].unique().tolist())
        chosen_unit = unit_id if unit_id is not None else int(available_units[0])
        if chosen_unit not in available_units:
            raise ValueError(f"unit_id={chosen_unit} dosyada bulunamadı. Mevcut motorlar: {available_units[:10]}")
        engine_df = df[df[ID_COL] == chosen_unit].copy()
        res = predictor.predict_engine(engine_df, model_key=model_key, include_shap=include_shap)
        res["available_units_in_file"] = available_units
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
