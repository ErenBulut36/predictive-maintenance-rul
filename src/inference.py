"""Canlı çıkarım (inference) servisi: özellik üretimi, RUL tahmini, risk alarmı ve SHAP tanısı."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.config import CYCLE_COL, ID_COL, MODELS_DIR
from src.explainability import compute_ensemble_shap, explain_single_row
from src.features import build_feature_matrix
from src.metrics import classify_risk
from src.modeling_utils import FoldEnsemble


class RULPredictor:
    """Eğitilmiş tabular ve derin öğrenme RUL modellerini tek arayüzden servis eder."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.feature_config: Dict[str, object] = json.loads(
            (self.models_dir / "feature_config.json").read_text(encoding="utf-8")
        )
        self.comparison: Dict[str, object] = json.loads(
            (self.models_dir / "comparison_results.json").read_text(encoding="utf-8")
        )
        self.selected_sensors: List[str] = list(self.feature_config["selected_sensors"])  # type: ignore[arg-type]
        self.selected_ops: List[str] = list(self.feature_config.get("selected_ops", []))  # type: ignore[arg-type]
        self.feature_cols: List[str] = list(self.feature_config["feature_cols"])  # type: ignore[arg-type]

        self.best_tree_key: str = str(self.comparison["best_tree_model"]["model_key"])
        self.best_deep_key: str = str(self.comparison["best_deep_model"]["model_key"])
        self.best_overall_key: str = str(self.comparison["best_overall_rmse"]["model_key"])

        self._tabular_cache: Dict[str, FoldEnsemble] = {}

    def get_tabular_model(self, model_key: Optional[str] = None) -> FoldEnsemble:
        key = model_key or self.best_tree_key
        if key not in self._tabular_cache:
            path = self.models_dir / f"{key}_ensemble.joblib"
            if not path.exists():
                raise FileNotFoundError(f"Model dosyası bulunamadı: {path}")
            self._tabular_cache[key] = joblib.load(path)
        return self._tabular_cache[key]

    def available_models(self) -> List[Dict[str, object]]:
        return list(self.comparison["models"])  # type: ignore[arg-type]

    def predict_engine(
        self,
        engine_raw_df: pd.DataFrame,
        model_key: Optional[str] = None,
        include_shap: bool = True,
        target_cycle: Optional[int] = None,
    ) -> Dict[str, object]:
        """Tek bir motorun ham sensör geçmişi için tüm döngülerde RUL tahmini ve SHAP tanısı üretir."""
        if engine_raw_df.empty:
            raise ValueError("Motor sensör verisi boş olamaz.")

        unique_units = engine_raw_df[ID_COL].unique()
        if len(unique_units) > 1:
            raise ValueError(
                f"predict_engine tek motor bekler, {len(unique_units)} farklı unit_id geldi."
            )
        unit_id = int(unique_units[0])
        chosen_key = model_key or self.best_overall_key

        feat_df, _ = build_feature_matrix(
            engine_raw_df,
            selected_sensors=self.selected_sensors,
            selected_ops=self.selected_ops,
        )
        feat_df = feat_df.sort_values(CYCLE_COL).reset_index(drop=True)

        # Seçilen modelle tüm yaşam yörüngesi boyunca RUL tahmini
        if chosen_key in ("cnn1d", "bilstm"):
            from src.train_deep import predict_deep_ensemble

            bundle_path = str(self.models_dir / f"{chosen_key}_ensemble.pt")
            traj_preds, _, _ = predict_deep_ensemble(bundle_path, feat_df, last_only=False)
        else:
            model = self.get_tabular_model(chosen_key)
            traj_preds = model.predict(feat_df)

        # Hedef döngü (belirtilmezse son gözlemlenen döngü)
        cycles = feat_df[CYCLE_COL].astype(int).to_numpy()
        if target_cycle is None:
            target_idx = len(feat_df) - 1
        else:
            matches = np.where(cycles == int(target_cycle))[0]
            target_idx = int(matches[0]) if len(matches) > 0 else int(np.argmin(np.abs(cycles - target_cycle)))

        current_cycle = int(cycles[target_idx])
        current_rul = float(max(traj_preds[target_idx], 0.0))
        risk_info = classify_risk(current_rul)

        # SHAP açıklaması (her zaman en iyi ağaç tabanlı modelin TreeSHAP motoruyla kesin katkı üretir)
        shap_explanation: Optional[Dict[str, object]] = None
        if include_shap:
            xai_key = chosen_key if chosen_key in ("lightgbm", "xgboost") else self.best_tree_key
            xai_model = self.get_tabular_model(xai_key)
            target_row_df = feat_df.iloc[[target_idx]]
            sv, base_val = compute_ensemble_shap(xai_model, target_row_df)
            shap_explanation = explain_single_row(
                shap_row=sv[0],
                base_value=base_val,
                feature_row=feat_df.iloc[target_idx],
                feature_cols=xai_model.feature_cols,
            )
            shap_explanation["xai_model_key"] = xai_key

        trajectory = [
            {
                "cycle": int(c),
                "predicted_rul": round(float(max(p, 0.0)), 2),
                "risk_code": classify_risk(float(p))["code"],
            }
            for c, p in zip(cycles, traj_preds)
        ]

        return {
            "unit_id": unit_id,
            "model_key": chosen_key,
            "observed_cycles": int(len(feat_df)),
            "target_cycle": current_cycle,
            "predicted_rul": round(current_rul, 2),
            "risk": risk_info,
            "trajectory": trajectory,
            "shap": shap_explanation,
        }
