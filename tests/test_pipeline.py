"""Birim ve entegrasyon testleri: metrik asimetrisi, nedensellik (zero leakage), çıkarım ve FastAPI."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.config import COLUMN_NAMES, CYCLE_COL, DEFAULT_SUBSET, ID_COL
from src.data_loader import load_cmapss, parse_uploaded_sensor_file
from src.features import build_feature_matrix
from src.inference import RULPredictor
from src.metrics import classify_risk, evaluate_predictions, nasa_asymmetric_score


def test_nasa_asymmetric_score_penalizes_late_more_than_early() -> None:
    y_true = np.array([50.0, 50.0, 50.0])
    # 15 döngü erken tahmin (güvenli) vs 15 döngü geç tahmin (tehlikeli)
    early_pred = np.array([35.0, 35.0, 35.0])
    late_pred = np.array([65.0, 65.0, 65.0])

    s_exact = nasa_asymmetric_score(y_true, y_true)
    s_early = nasa_asymmetric_score(y_true, early_pred)
    s_late = nasa_asymmetric_score(y_true, late_pred)

    assert s_exact == 0.0
    assert s_early > 0.0
    assert s_late > s_early * 1.5  # Geç tahmin açıkça daha ağır cezalandırılmalı


def test_evaluate_predictions_and_risk_levels() -> None:
    metrics = evaluate_predictions(np.array([10.0, 40.0, 90.0]), np.array([12.0, 35.0, 85.0]))
    assert metrics["rmse"] > 0
    assert metrics["nasa_score"] > 0
    assert abs(metrics["early_rate_pct"] + metrics["late_rate_pct"] - 100.0) < 1e-6

    assert classify_risk(15.0)["code"] == "critical"
    assert classify_risk(45.0)["code"] == "warning"
    assert classify_risk(85.0)["code"] == "normal"


def test_feature_engineering_is_strictly_causal_and_unit_isolated() -> None:
    """Gelecek döngüleri değiştirmenin geçmiş döngü özelliklerini etkilemediğini doğrular (sıfır sızıntı)."""
    _, test_df, _ = load_cmapss(DEFAULT_SUBSET)
    eng1 = test_df[test_df[ID_COL] == 1].head(45).copy()
    eng2 = test_df[test_df[ID_COL] == 2].head(45).copy()
    base_df = pd.concat([eng1, eng2], ignore_index=True)

    sensors = ["s2", "s4", "s7", "s11", "s12", "s15"]
    feat_orig, feature_cols = build_feature_matrix(base_df, selected_sensors=sensors)

    # Motor 1'in 25. döngüden sonraki tüm sensör değerlerini ve Motor 2'nin tamamını boz
    perturbed = base_df.copy()
    mask_future_u1 = (perturbed[ID_COL] == 1) & (perturbed[CYCLE_COL] > 25)
    mask_u2 = perturbed[ID_COL] == 2
    for s in sensors:
        perturbed.loc[mask_future_u1, s] += 999.0
        perturbed.loc[mask_u2, s] -= 500.0

    feat_pert, _ = build_feature_matrix(perturbed, selected_sensors=sensors)

    # Motor 1'in ilk 25 döngüsü birebir aynı kalmalıdır!
    orig_prefix = feat_orig[(feat_orig[ID_COL] == 1) & (feat_orig[CYCLE_COL] <= 25)][feature_cols].to_numpy()
    pert_prefix = feat_pert[(feat_pert[ID_COL] == 1) & (feat_pert[CYCLE_COL] <= 25)][feature_cols].to_numpy()
    np.testing.assert_allclose(orig_prefix, pert_prefix, rtol=0.0, atol=1e-10)


def test_parse_uploaded_csv_and_short_engine_inference() -> None:
    """30 döngüden kısa bir motor kaydında hem tabular hem derin öğrenme + SHAP çıkarımı hatasız çalışmalıdır."""
    _, test_df, _ = load_cmapss(DEFAULT_SUBSET)
    short_eng = test_df[test_df[ID_COL] == 1].head(12)[COLUMN_NAMES].copy()

    # CSV roundtrip testi
    csv_bytes = short_eng.to_csv(index=False).encode("utf-8")
    parsed = parse_uploaded_sensor_file(csv_bytes)
    assert parsed.shape == short_eng.shape

    predictor = RULPredictor()
    res_tree = predictor.predict_engine(parsed, model_key=predictor.best_tree_key, include_shap=True)
    assert res_tree["predicted_rul"] >= 0.0
    assert len(res_tree["trajectory"]) == 12
    assert res_tree["shap"] is not None
    assert len(res_tree["shap"]["diagnostic_lines"]) >= 1

    # Derin öğrenme modeli de 12 döngülük kısa seride sol-dolgu (left-padding) ile çalışmalı
    res_deep = predictor.predict_engine(parsed, model_key=predictor.best_deep_key, include_shap=False)
    assert res_deep["predicted_rul"] >= 0.0
    assert len(res_deep["trajectory"]) == 12


def test_fastapi_endpoints_end_to_end() -> None:
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_models = client.get("/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) == 6

    _, test_df, _ = load_cmapss(DEFAULT_SUBSET)
    sample_eng = test_df[test_df[ID_COL] == 31][COLUMN_NAMES].copy()
    records = sample_eng.drop(columns=[ID_COL]).to_dict(orient="records")

    r_pred = client.post("/predict", json={"unit_id": 31, "include_shap": True, "records": records})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["unit_id"] == 31
    assert body["predicted_rul"] >= 0.0
    assert body["risk"]["code"] in {"critical", "warning", "normal"}
    assert body["shap"] is not None
