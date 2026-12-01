"""SHAP tabanlı Açıklanabilir Yapay Zeka (XAI) ve sensör bazlı Türkçe kök neden motoru."""

from __future__ import annotations

import json
import warnings
from typing import Dict, List, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import (
    CYCLE_COL,
    DATA_PROCESSED_DIR,
    DEFAULT_SUBSET,
    FIGURES_DIR,
    ID_COL,
    MODELS_DIR,
    REPORTS_DIR,
    SENSOR_METADATA,
)
from src.features import format_group_label, map_feature_to_group
from src.modeling_utils import FoldEnsemble

warnings.filterwarnings("ignore", category=UserWarning)

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def compute_ensemble_shap(
    ensemble: FoldEnsemble,
    X: pd.DataFrame,
) -> Tuple[np.ndarray, float]:
    """5-katmanlı ağaç tabanlı FoldEnsemble için ortalama TreeSHAP matrisini ve taban değeri hesaplar.

    SHAP değerleri toplamsal (additive) olduğundan 5 katmanın ortalaması da birebir
    ensemble tahminine eşittir: base_value + sum(shap_row) == ensemble.predict(row).
    """
    X_in = X[ensemble.feature_cols]
    shap_accum: np.ndarray | None = None
    base_values: List[float] = []

    for model in ensemble.models:
        explainer = shap.TreeExplainer(model)
        sv = np.asarray(explainer.shap_values(X_in), dtype=np.float64)
        if sv.ndim == 3:
            sv = sv[:, :, 0]
        ev = explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            ev_scalar = float(np.asarray(ev).ravel()[0])
        else:
            ev_scalar = float(ev)
        base_values.append(ev_scalar)
        shap_accum = sv if shap_accum is None else (shap_accum + sv)

    assert shap_accum is not None
    mean_shap = shap_accum / len(ensemble.models)
    mean_base = float(np.mean(base_values))
    return mean_shap, mean_base


def aggregate_shap_by_group(
    shap_matrix: np.ndarray,
    feature_cols: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """Türetilmiş özelliklerin SHAP değerlerini kaynak fiziksel sensör/grup bazında toplar."""
    group_to_indices: Dict[str, List[int]] = {}
    for idx, col in enumerate(feature_cols):
        grp = map_feature_to_group(col)
        group_to_indices.setdefault(grp, []).append(idx)

    group_names = list(group_to_indices.keys())
    grouped = np.zeros((shap_matrix.shape[0], len(group_names)), dtype=np.float64)
    for g_idx, g_name in enumerate(group_names):
        grouped[:, g_idx] = shap_matrix[:, group_to_indices[g_name]].sum(axis=1)

    return pd.DataFrame(grouped, columns=group_names), group_names


def explain_single_row(
    shap_row: np.ndarray,
    base_value: float,
    feature_row: pd.Series,
    feature_cols: Sequence[str],
    top_k: int = 5,
) -> Dict[str, object]:
    """Tek bir motor gözlemi için sensör bazlı SHAP dağılımı ve Türkçe mühendislik tanısı üretir."""
    grouped_df, _ = aggregate_shap_by_group(shap_row.reshape(1, -1), feature_cols)
    group_impacts = grouped_df.iloc[0]

    # Negatif (ömrü kısaltan) ve pozitif (sağlıklı/koruyucu) etkileri ayır
    neg_impacts = group_impacts[group_impacts < -0.1].sort_values(ascending=True)
    pos_impacts = group_impacts[group_impacts > 0.1].sort_values(ascending=False)

    total_neg = float(abs(neg_impacts.sum())) if len(neg_impacts) > 0 else 0.0
    total_abs = float(np.abs(group_impacts).sum()) + 1e-9

    contributions: List[Dict[str, object]] = []
    for grp, val in group_impacts.reindex(group_impacts.abs().sort_values(ascending=False).index).items():
        val_f = float(val)
        delta_col = f"{grp}_base_delta"
        direction_tr = "değişim"
        sensor_val = None
        baseline_delta = None
        if grp in SENSOR_METADATA:
            sensor_val = float(feature_row.get(grp, np.nan))
            if delta_col in feature_row.index:
                baseline_delta = float(feature_row[delta_col])
                if baseline_delta > 1e-4:
                    direction_tr = "yükseliş"
                elif baseline_delta < -1e-4:
                    direction_tr = "düşüş"
                else:
                    direction_tr = "kararlı seyir"

        neg_share_pct = (abs(val_f) / total_neg * 100.0) if (val_f < 0 and total_neg > 0) else 0.0
        abs_share_pct = abs(val_f) / total_abs * 100.0

        contributions.append(
            {
                "group": grp,
                "label": format_group_label(grp),
                "shap_cycles": round(val_f, 2),
                "abs_share_pct": round(abs_share_pct, 1),
                "neg_share_pct": round(neg_share_pct, 1),
                "direction_tr": direction_tr,
                "sensor_value": None if sensor_val is None or np.isnan(sensor_val) else round(sensor_val, 3),
                "baseline_delta": None if baseline_delta is None or np.isnan(baseline_delta) else round(baseline_delta, 4),
            }
        )

    # Somut Türkçe mühendislik tanı cümleleri
    diagnostic_lines: List[str] = []
    neg_items = [c for c in contributions if float(c["shap_cycles"]) < -0.5][:top_k]
    pos_items = [c for c in contributions if float(c["shap_cycles"]) > 0.5][:3]

    for item in neg_items:
        grp = str(item["group"])
        label = str(item["label"])
        cyc = float(item["shap_cycles"])
        share = float(item["neg_share_pct"])
        if grp in SENSOR_METADATA:
            direction = str(item["direction_tr"])
            line = (
                f"**{label}** değerindeki **{direction}**, kalan faydalı ömrü yaklaşık "
                f"**{cyc:.1f} döngü** azalttı (toplam ömür düşüşünün **%{share:.1f}**'i)."
            )
        elif grp == "cycle":
            line = (
                f"**{label}** ({int(feature_row.get('cycle', 0))} döngü), birikimli yorulma etkisiyle "
                f"kalan ömrü **{cyc:.1f} döngü** düşürdü (negatif etkinin **%{share:.1f}**'i)."
            )
        else:
            line = (
                f"**{label}** değişimi, kalan faydalı ömrü **{cyc:.1f} döngü** azalttı "
                f"(negatif etkinin **%{share:.1f}**'i)."
            )
        diagnostic_lines.append(line)

    if not diagnostic_lines:
        diagnostic_lines.append(
            "Sensörlerde belirgin bir bozulma baskısı tespit edilmedi; motor sağlıklı çalışma platosunda."
        )

    protective_lines: List[str] = []
    for item in pos_items:
        protective_lines.append(
            f"**{item['label']}** sağlıklı seyriyle kalan ömrü **+{float(item['shap_cycles']):.1f} döngü** destekledi."
        )

    predicted_raw = float(base_value + float(shap_row.sum()))
    return {
        "base_value": round(base_value, 2),
        "predicted_rul": round(max(predicted_raw, 0.0), 2),
        "top_negative_drivers": neg_items,
        "top_positive_drivers": pos_items,
        "all_contributions": contributions,
        "diagnostic_lines": diagnostic_lines,
        "protective_lines": protective_lines,
    }


def _plot_global_beeswarm(shap_values: np.ndarray, X: pd.DataFrame, out_path: str) -> None:
    plt.figure(figsize=(11, 7.2))
    shap.summary_plot(shap_values, X, max_display=18, show=False)
    plt.title("SHAP Global Özellik Etkisi (En Önemli 18 Zaman Serisi Özelliği)", fontweight="bold", pad=14)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _plot_sensor_importance(grouped_shap: pd.DataFrame, out_path: str) -> pd.DataFrame:
    mean_abs = grouped_shap.abs().mean(axis=0).sort_values(ascending=False)
    imp_df = pd.DataFrame(
        {
            "group": mean_abs.index,
            "label": [format_group_label(g) for g in mean_abs.index],
            "mean_abs_shap_cycles": np.round(mean_abs.values, 3),
        }
    )
    top_df = imp_df.head(14).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    bars = ax.barh(top_df["label"], top_df["mean_abs_shap_cycles"], color="#2563eb", alpha=0.88)
    ax.set_title("Fiziksel Sensör Bazında Ortalama Mutlak SHAP Etkisi (RUL Döngü Cinsinden)", fontweight="bold")
    ax.set_xlabel("Ortalama |SHAP| Katkısı (Döngü)")
    for bar, val in zip(bars, top_df["mean_abs_shap_cycles"]):
        ax.text(val + 0.08, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, top_df["mean_abs_shap_cycles"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return imp_df


def _plot_local_waterfall(
    explanation: Dict[str, object],
    unit_id: int,
    cycle: int,
    true_rul: float,
    out_path: str,
) -> None:
    contribs = explanation["all_contributions"]  # type: ignore[assignment]
    top_items = list(contribs[:10])[::-1]  # type: ignore[index]
    labels = [str(item["label"]) for item in top_items]
    vals = [float(item["shap_cycles"]) for item in top_items]
    colors = ["#ef4444" if v < 0 else "#10b981" for v in vals]

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    bars = ax.barh(labels, vals, color=colors, alpha=0.9)
    ax.axvline(0.0, color="#1e293b", linewidth=1.2)
    ax.set_title(
        f"Test Motoru #{unit_id} (Döngü {cycle}) — Sensör Bazlı SHAP Kök Neden Analizi\n"
        f"Taban Değer: {explanation['base_value']:.1f} → Tahmin: {explanation['predicted_rul']:.1f} döngü "
        f"(Gerçek RUL: {true_rul:.0f} döngü)",
        fontweight="bold",
    )
    ax.set_xlabel("Kalan Faydalı Ömre Katkı (SHAP — Döngü)")

    span = max(abs(min(vals, default=-1.0)), abs(max(vals, default=1.0)), 1.0)
    ax.set_xlim(-span * 1.28, span * 1.28)
    for bar, val in zip(bars, vals):
        offset = span * 0.03 if val >= 0 else -span * 0.03
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_explainability(subset: str = DEFAULT_SUBSET) -> Dict[str, object]:
    """En iyi ağaç tabanlı model üzerinde global ve lokal SHAP analizi gerçekleştirir."""
    comp = json.loads((MODELS_DIR / "comparison_results.json").read_text(encoding="utf-8"))
    best_tree_key = str(comp["best_tree_model"]["model_key"])
    best_tree_name = str(comp["best_tree_model"]["display_name"])

    ensemble: FoldEnsemble = joblib.load(MODELS_DIR / f"{best_tree_key}_ensemble.joblib")
    test_feat = pd.read_parquet(DATA_PROCESSED_DIR / f"test_features_{subset}.parquet")
    preds_last = pd.read_parquet(MODELS_DIR / "test_last_preds_all.parquet")

    # 100 test motorunun son döngüleri (resmi değerlendirme noktaları)
    test_last = (
        test_feat.sort_values([ID_COL, CYCLE_COL])
        .groupby(ID_COL, as_index=False)
        .tail(1)
        .sort_values(ID_COL)
        .reset_index(drop=True)
    )
    X_test_last = test_last[ensemble.feature_cols]

    print(f"[XAI] TreeSHAP hesaplanıyor -> Model: {best_tree_name} ({len(X_test_last)} test motoru)...")
    shap_values, base_value = compute_ensemble_shap(ensemble, X_test_last)
    grouped_shap, _ = aggregate_shap_by_group(shap_values, ensemble.feature_cols)

    # Global grafikler
    _plot_global_beeswarm(shap_values, X_test_last, str(FIGURES_DIR / "09_shap_global_beeswarm.png"))
    sensor_imp_df = _plot_sensor_importance(grouped_shap, str(FIGURES_DIR / "10_shap_sensor_importance.png"))

    # En kritik test motorunu bul (en düşük gerçek RUL'lu motorlar içinden)
    preds_sorted = preds_last.sort_values("rul_true", ascending=True).reset_index(drop=True)
    critical_examples: List[Dict[str, object]] = []
    for row_idx in range(min(3, len(preds_sorted))):
        uid = int(preds_sorted.loc[row_idx, ID_COL])
        true_rul = float(preds_sorted.loc[row_idx, "rul_true"])
        pos = int(test_last.index[test_last[ID_COL] == uid][0])
        cycle = int(test_last.loc[pos, CYCLE_COL])
        exp = explain_single_row(
            shap_row=shap_values[pos],
            base_value=base_value,
            feature_row=test_last.loc[pos],
            feature_cols=ensemble.feature_cols,
        )
        exp["unit_id"] = uid
        exp["cycle"] = cycle
        exp["true_rul"] = true_rul
        critical_examples.append(exp)

        if row_idx == 0:
            _plot_local_waterfall(
                exp,
                unit_id=uid,
                cycle=cycle,
                true_rul=true_rul,
                out_path=str(FIGURES_DIR / "11_shap_critical_engine_waterfall.png"),
            )

    summary: Dict[str, object] = {
        "xai_model_key": best_tree_key,
        "xai_model_name": best_tree_name,
        "base_value": round(base_value, 2),
        "global_sensor_importance": sensor_imp_df.to_dict(orient="records"),
        "critical_engine_diagnostics": critical_examples,
    }
    out_json = REPORTS_DIR / "shap_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # İlk kritik motorun Türkçe teşhisini konsola yaz
    first = critical_examples[0]
    print(
        f"\n[XAI] Örnek Kritik Motor Tanısı -> Motor #{first['unit_id']} "
        f"(Gerçek RUL: {first['true_rul']:.0f}, Tahmin: {first['predicted_rul']:.1f}):"
    )
    for line in first["diagnostic_lines"]:  # type: ignore[attr-defined]
        print(f"  * {line}")
    print(f"[XAI] Tamamlandı -> {out_json}")
    return summary


if __name__ == "__main__":
    run_explainability(DEFAULT_SUBSET)
