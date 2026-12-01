"""Motor bazlı (GroupKFold) tabular model eğitimi: Ridge, Random Forest, LightGBM ve XGBoost."""

from __future__ import annotations

import json
import time
import warnings
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CYCLE_COL,
    DATA_PROCESSED_DIR,
    DEFAULT_SUBSET,
    ID_COL,
    MODELS_DIR,
    N_SPLITS,
    RANDOM_SEED,
    RUL_CLIP,
)
from src.data_loader import load_cmapss
from src.eda import select_informative_columns
from src.features import build_feature_matrix
from src.metrics import evaluate_predictions
from src.modeling_utils import FoldEnsemble

warnings.filterwarnings("ignore", category=UserWarning)


def prepare_tabular_datasets(
    subset: str = DEFAULT_SUBSET,
    rul_clip: int = RUL_CLIP,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], Dict[str, object]]:
    """Ham veriyi yükler, sensörleri seçer, nedensel özellikleri üretir ve diske kaydeder."""
    train_df, test_df, y_test = load_cmapss(subset=subset, rul_clip=rul_clip)
    selected_sensors, selected_ops, dropped_cols, _ = select_informative_columns(train_df)

    train_feat, feature_cols = build_feature_matrix(
        train_df, selected_sensors=selected_sensors, selected_ops=selected_ops
    )
    test_feat, _ = build_feature_matrix(
        test_df, selected_sensors=selected_sensors, selected_ops=selected_ops
    )

    train_feat.to_parquet(DATA_PROCESSED_DIR / f"train_features_{subset}.parquet", index=False)
    test_feat.to_parquet(DATA_PROCESSED_DIR / f"test_features_{subset}.parquet", index=False)

    feature_config: Dict[str, object] = {
        "subset": subset,
        "rul_clip": rul_clip,
        "selected_sensors": selected_sensors,
        "selected_ops": selected_ops,
        "dropped_columns": dropped_cols,
        "feature_cols": feature_cols,
        "num_features": len(feature_cols),
    }
    (MODELS_DIR / "feature_config.json").write_text(
        json.dumps(feature_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return train_feat, test_feat, y_test, feature_cols, feature_config


def _train_model_cv(
    model_key: str,
    train_feat: pd.DataFrame,
    feature_cols: List[str],
    n_splits: int = N_SPLITS,
) -> Tuple[FoldEnsemble, np.ndarray, float]:
    """Motor bazlı GroupKFold çapraz doğrulama ile tek bir model ailesini eğitir."""
    X = train_feat[feature_cols]
    y = train_feat["rul"].to_numpy(dtype=np.float64)
    groups = train_feat[ID_COL].to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros(len(train_feat), dtype=np.float64)
    fold_models: List[object] = []

    t0 = time.perf_counter()
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        X_va, y_va = X.iloc[va_idx], y[va_idx]

        if model_key == "ridge":
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(alpha=150.0, random_state=RANDOM_SEED + fold)),
                ]
            )
            model.fit(X_tr, y_tr)

        elif model_key == "random_forest":
            model = RandomForestRegressor(
                n_estimators=220,
                max_depth=12,
                min_samples_leaf=8,
                max_features=0.35,
                n_jobs=-1,
                random_state=RANDOM_SEED + fold,
            )
            model.fit(X_tr, y_tr)

        elif model_key == "lightgbm":
            model = lgb.LGBMRegressor(
                n_estimators=2000,
                learning_rate=0.025,
                num_leaves=23,
                max_depth=6,
                min_child_samples=35,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=RANDOM_SEED + fold,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
            )

        elif model_key == "xgboost":
            model = xgb.XGBRegressor(
                n_estimators=2000,
                learning_rate=0.025,
                max_depth=5,
                min_child_weight=15,
                subsample=0.8,
                colsample_bytree=0.6,
                reg_alpha=1.0,
                reg_lambda=5.0,
                tree_method="hist",
                early_stopping_rounds=60,
                random_state=RANDOM_SEED + fold,
                n_jobs=-1,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        else:
            raise ValueError(f"Bilinmeyen tabular model: {model_key}")

        oof_preds[va_idx] = np.clip(model.predict(X_va), 0.0, None)
        fold_models.append(model)

    elapsed = time.perf_counter() - t0
    ensemble = FoldEnsemble(models=fold_models, feature_cols=feature_cols, name=model_key)
    return ensemble, oof_preds, elapsed


def train_all_tabular(subset: str = DEFAULT_SUBSET) -> Dict[str, Dict[str, object]]:
    """4 tabular modeli (Ridge, Random Forest, LightGBM, XGBoost) eğitir ve değerlendirir."""
    train_feat, test_feat, y_test, feature_cols, _ = prepare_tabular_datasets(subset=subset)

    # Resmi NASA C-MAPSS test değerlendirmesi: her test motorunun son gözlenen döngüsü
    test_last = (
        test_feat.sort_values([ID_COL, CYCLE_COL])
        .groupby(ID_COL, as_index=False)
        .tail(1)
        .sort_values(ID_COL)
        .reset_index(drop=True)
    )
    y_test_sorted = y_test.sort_values(ID_COL).reset_index(drop=True)
    assert np.array_equal(test_last[ID_COL].to_numpy(), y_test_sorted[ID_COL].to_numpy())
    y_test_true = y_test_sorted["rul_true"].to_numpy(dtype=np.float64)

    model_specs = [
        ("ridge", "Ridge Regression (Baseline)", "Baseline"),
        ("random_forest", "Random Forest (Baseline)", "Baseline"),
        ("lightgbm", "LightGBM (Gradient Boosting)", "Tabular Ana Model"),
        ("xgboost", "XGBoost (Gradient Boosting)", "Tabular Ana Model"),
    ]

    results: Dict[str, Dict[str, object]] = {}
    pred_last_df = y_test_sorted[[ID_COL, "max_cycle", "rul_true"]].copy()
    pred_traj_df = test_feat[[ID_COL, CYCLE_COL, "rul_true_cycle"]].copy()

    for key, display_name, category in model_specs:
        print(f"\n[TABULAR] Eğitiliyor: {display_name} ({N_SPLITS}-Fold GroupKFold)...")
        ensemble, oof_preds, elapsed = _train_model_cv(key, train_feat, feature_cols)

        cv_metrics = evaluate_predictions(train_feat["rul"].to_numpy(), oof_preds)
        test_last_preds = ensemble.predict(test_last)
        test_metrics = evaluate_predictions(y_test_true, test_last_preds)
        test_traj_preds = ensemble.predict(test_feat)

        joblib.dump(ensemble, MODELS_DIR / f"{key}_ensemble.joblib")

        pred_last_df[f"pred_{key}"] = test_last_preds
        pred_traj_df[f"pred_{key}"] = test_traj_preds

        results[key] = {
            "model_key": key,
            "display_name": display_name,
            "category": category,
            "train_seconds": round(elapsed, 2),
            "cv_metrics": cv_metrics,
            "test_metrics": test_metrics,
        }
        print(
            f"  -> CV RMSE: {cv_metrics['rmse']:.2f} | "
            f"Test RMSE: {test_metrics['rmse']:.2f} | "
            f"Test MAE: {test_metrics['mae']:.2f} | "
            f"NASA Skoru: {test_metrics['nasa_score']:.1f} | "
            f"Süre: {elapsed:.1f}s"
        )

    (MODELS_DIR / "tabular_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pred_last_df.to_parquet(MODELS_DIR / "test_last_preds_tabular.parquet", index=False)
    pred_traj_df.to_parquet(MODELS_DIR / "test_traj_preds_tabular.parquet", index=False)
    print(f"\n[TABULAR] Tüm sonuçlar kaydedildi -> {MODELS_DIR / 'tabular_results.json'}")
    return results


if __name__ == "__main__":
    train_all_tabular(DEFAULT_SUBSET)
