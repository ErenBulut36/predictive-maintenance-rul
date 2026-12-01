"""Sızıntısız (causal) domain-odaklı zaman serisi özellik mühendisliği modülü."""

from __future__ import annotations

import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.config import (
    BASELINE_CYCLES,
    CYCLE_COL,
    EMA_SPANS,
    ID_COL,
    ROLLING_WINDOWS,
    SENSOR_METADATA,
    SLOPE_WINDOWS,
)


def _causal_rolling_slope(values: np.ndarray, window: int) -> np.ndarray:
    """Tek bir motor serisi için tamamen nedensel (causal) kayar pencere OLS eğimi hesaplar.

    t anındaki eğim yalnızca [max(0, t-window+1) .. t] geçmiş gözlemlerini kullanır.
    """
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return out

    # İlk (window - 1) adım için büyüyen pencere (expanding causal window)
    prefix_limit = min(n, window)
    for idx in range(1, prefix_limit):
        k = idx + 1
        x = np.arange(k, dtype=np.float64)
        x_centered = x - x.mean()
        denom = float(np.dot(x_centered, x_centered))
        if denom > 0.0:
            out[idx] = float(np.dot(x_centered, values[:k]) / denom)

    # Tam pencereler için vektörleştirilmiş 1D konvolüsyon
    if n >= window:
        x_full = np.arange(window, dtype=np.float64)
        x_centered = x_full - x_full.mean()
        weights = x_centered / float(np.dot(x_centered, x_centered))
        out[window - 1 :] = np.convolve(values, weights[::-1], mode="valid")

    return out


def _causal_baseline_mean(values: np.ndarray, baseline_cycles: int) -> np.ndarray:
    """Her t anı için yalnızca ilk min(t+1, baseline_cycles) döngünün ortalamasını verir.

    Böylece t < baseline_cycles anlarında gelecekteki döngülerden veri sızıntısı olmaz.
    """
    n = len(values)
    cumsum = np.cumsum(values, dtype=np.float64)
    counts = np.arange(1, n + 1, dtype=np.float64)
    expanding_mean = cumsum / counts
    if n <= baseline_cycles:
        return expanding_mean
    out = np.empty(n, dtype=np.float64)
    out[:baseline_cycles] = expanding_mean[:baseline_cycles]
    out[baseline_cycles:] = expanding_mean[baseline_cycles - 1]
    return out


def _build_engine_features(
    engine_df: pd.DataFrame,
    selected_sensors: Sequence[str],
    selected_ops: Sequence[str],
) -> pd.DataFrame:
    """Tek bir motorun zaman serisinden tüm nedensel özellikleri üretir."""
    edf = engine_df.sort_values(CYCLE_COL).reset_index(drop=True)
    feat: Dict[str, np.ndarray] = {
        ID_COL: edf[ID_COL].to_numpy(),
        CYCLE_COL: edf[CYCLE_COL].to_numpy(dtype=np.float64),
    }

    for op_col in selected_ops:
        if op_col in edf.columns:
            feat[op_col] = edf[op_col].to_numpy(dtype=np.float64)

    for s in selected_sensors:
        vals = edf[s].to_numpy(dtype=np.float64)
        series = pd.Series(vals)
        feat[s] = vals

        # Hareketli ortalama ve standart sapma (yalnızca geçmişe bakan)
        for w in ROLLING_WINDOWS:
            feat[f"{s}_rmean_{w}"] = series.rolling(window=w, min_periods=1).mean().to_numpy(dtype=np.float64)
            feat[f"{s}_rstd_{w}"] = (
                series.rolling(window=w, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float64)
            )

        # Üstel hareketli ortalama (EMA)
        ema_map: Dict[int, np.ndarray] = {}
        for span in EMA_SPANS:
            ema_arr = series.ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)
            ema_map[span] = ema_arr
            feat[f"{s}_ema_{span}"] = ema_arr

        # Kısa/uzun EMA momentum farkı (ivmelenen bozulma sinyali)
        if len(EMA_SPANS) >= 2:
            short_span, long_span = min(EMA_SPANS), max(EMA_SPANS)
            feat[f"{s}_ema_diff"] = ema_map[short_span] - ema_map[long_span]

        # Nedensel doğrusal eğim (bozulma hızı)
        for w in SLOPE_WINDOWS:
            feat[f"{s}_slope_{w}"] = _causal_rolling_slope(vals, window=w)

        # Sağlıklı başlangıç durumundan sapma (baseline delta)
        base_mean = _causal_baseline_mean(vals, baseline_cycles=BASELINE_CYCLES)
        short_ema = ema_map[min(EMA_SPANS)] if EMA_SPANS else vals
        feat[f"{s}_base_delta"] = short_ema - base_mean

    # Fiziksel havacılık sensör oranları (ilgili sensörler mevcutsa)
    sensor_set = set(selected_sensors)
    if {"s11", "s7"}.issubset(sensor_set):
        feat["phys_hpc_pressure_ratio"] = feat["s11_ema_5"] / (feat["s7_ema_5"] + 1e-6)
    if {"s4", "s2"}.issubset(sensor_set):
        feat["phys_thermal_ratio"] = feat["s4_ema_5"] / (feat["s2_ema_5"] + 1e-6)
    if {"s8", "s9"}.issubset(sensor_set):
        feat["phys_speed_ratio"] = feat["s8_ema_5"] / (feat["s9_ema_5"] + 1e-6)
    if {"s20", "s21"}.issubset(sensor_set):
        feat["phys_coolant_ratio"] = feat["s20_ema_5"] / (feat["s21_ema_5"] + 1e-6)
    if {"s12", "s4"}.issubset(sensor_set):
        feat["phys_fuel_temp_ratio"] = feat["s12_ema_5"] / (feat["s4_ema_5"] + 1e-6)

    out_df = pd.DataFrame(feat)
    # Varsa hedef sütunları taşı
    for extra_col in ("rul_raw", "rul", "rul_true_cycle"):
        if extra_col in edf.columns:
            out_df[extra_col] = edf[extra_col].to_numpy()
    return out_df


def build_feature_matrix(
    df: pd.DataFrame,
    selected_sensors: Sequence[str],
    selected_ops: Sequence[str] = (),
) -> Tuple[pd.DataFrame, List[str]]:
    """Tüm motorlar için sızıntısız zaman serisi özellik matrisini oluşturur.

    Returns:
        (featured_df, feature_columns)
    """
    frames = [
        _build_engine_features(group, selected_sensors=selected_sensors, selected_ops=selected_ops)
        for _, group in df.groupby(ID_COL, sort=True)
    ]
    featured_df = pd.concat(frames, ignore_index=True)

    excluded = {ID_COL, "rul_raw", "rul", "rul_true_cycle"}
    feature_cols = [c for c in featured_df.columns if c not in excluded]
    featured_df[feature_cols] = featured_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return featured_df, feature_cols


_SENSOR_PREFIX_RE = re.compile(r"^(s\d+)(?:_|$)")

PHYSICS_FEATURE_LABELS: Dict[str, str] = {
    "phys_hpc_pressure_ratio": "HPC Basınç Oranı (Ps30 / P30)",
    "phys_thermal_ratio": "Termal Yük Oranı (T50 / T24)",
    "phys_speed_ratio": "Fan / Çekirdek Devir Oranı (Nf / Nc)",
    "phys_coolant_ratio": "HPT / LPT Soğutma Akış Oranı (W31 / W32)",
    "phys_fuel_temp_ratio": "Yakıt / Egzos Sıcaklık Oranı (phi / T50)",
    "cycle": "Motor Çalışma Yaşı (Döngü Sayısı)",
}


def map_feature_to_group(feature_name: str) -> str:
    """Türetilmiş özellik adını kaynak fiziksel sensör veya grup anahtarına eşler."""
    match = _SENSOR_PREFIX_RE.match(feature_name)
    if match:
        return match.group(1)
    return feature_name


def format_group_label(group_key: str) -> str:
    """Sensör veya fiziksel grup anahtarını okunabilir Türkçe açıklamaya çevirir."""
    if group_key in SENSOR_METADATA:
        meta = SENSOR_METADATA[group_key]
        return f"Sensör {group_key[1:]} ({meta['code']} — {meta['name_tr']})"
    return PHYSICS_FEATURE_LABELS.get(group_key, group_key)
