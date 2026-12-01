"""Kestirimci bakım değerlendirme metrikleri: RMSE, MAE, R², NASA PHM08 Asimetrik Skoru ve risk sınıfları."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import RISK_THRESHOLDS


def nasa_asymmetric_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """NASA C-MAPSS / PHM08 Asimetrik Ceza Skoru (düşük = daha iyi).

    d = y_pred - y_true:
      - d < 0 (erken tahmin): exp(-d / 13) - 1  (daha hafif ceza)
      - d >= 0 (geç tahmin) : exp( d / 10) - 1  (ağır ceza — arızayı kaçırma riski)
    """
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_t.shape != y_p.shape:
        raise ValueError(f"Boyut uyuşmazlığı: y_true={y_t.shape}, y_pred={y_p.shape}")

    diff = y_p - y_t
    # Aşırı uç tahminlerde float64 taşmasını önlemek için güvenli sınır
    diff_safe = np.clip(diff, -500.0, 500.0)
    penalties = np.where(
        diff_safe < 0.0,
        np.exp(-diff_safe / 13.0) - 1.0,
        np.exp(diff_safe / 10.0) - 1.0,
    )
    return float(np.sum(penalties))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Kapsamlı regresyon ve kestirimci bakım metrik sözlüğü döndürür."""
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64).ravel(), 0.0, None)

    diff = y_p - y_t
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))
    nasa_sum = nasa_asymmetric_score(y_t, y_p)
    nasa_mean = float(nasa_sum / max(len(y_t), 1))
    early_rate = float(np.mean(diff < 0.0) * 100.0)
    late_rate = float(np.mean(diff > 0.0) * 100.0)
    mean_bias = float(np.mean(diff))
    max_late_error = float(np.max(np.maximum(diff, 0.0)))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "nasa_score": round(nasa_sum, 2),
        "nasa_mean_score": round(nasa_mean, 4),
        "early_rate_pct": round(early_rate, 2),
        "late_rate_pct": round(late_rate, 2),
        "mean_bias": round(mean_bias, 4),
        "max_late_error": round(max_late_error, 2),
    }


def classify_risk(rul_value: float) -> Dict[str, Any]:
    """Tahmin edilen RUL değerine göre bakım risk seviyesi ve eylem önerisi döndürür."""
    rul = float(max(rul_value, 0.0))
    if rul < RISK_THRESHOLDS["critical"]:
        return {
            "code": "critical",
            "level": "KRİTİK",
            "color": "#ef4444",
            "badge_emoji": "🔴",
            "action_tr": (
                "Acil bakım gerekli! Motor arıza eşiğine çok yakın; en kısa sürede "
                "operasyondan çekilip boroskop/kompresör denetimi yapılmalıdır."
            ),
        }
    if rul < RISK_THRESHOLDS["warning"]:
        return {
            "code": "warning",
            "level": "UYARI",
            "color": "#f59e0b",
            "badge_emoji": "🟡",
            "action_tr": (
                "Planlı bakım penceresi açıldı. Sensör trendleri yakından izlenmeli "
                "ve yakın dönem bakım takvimine alınmalıdır."
            ),
        }
    return {
        "code": "normal",
        "level": "NORMAL",
        "color": "#10b981",
        "badge_emoji": "🟢",
        "action_tr": (
            "Motor sağlıklı çalışma bölgesinde. Standart periyodik izlemeye devam edilebilir."
        ),
    }
