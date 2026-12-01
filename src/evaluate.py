"""6 modelin ortak NASA C-MAPSS test setinde adil kıyaslanması ve hata analizi modülü."""

from __future__ import annotations

import json
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CYCLE_COL, FIGURES_DIR, ID_COL, MODELS_DIR, REPORTS_DIR

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def _plot_model_comparison(comp_df: pd.DataFrame, out_path: str) -> None:
    df_sorted = comp_df.sort_values("test_rmse", ascending=True).reset_index(drop=True)
    cat_palette = {
        "Baseline": "#64748b",
        "Tabular Ana Model": "#2563eb",
        "Derin Öğrenme (PyTorch)": "#7c3aed",
    }
    colors = [cat_palette.get(c, "#0ea5e9") for c in df_sorted["category"]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Test RMSE
    bars0 = axes[0].barh(df_sorted["display_name"], df_sorted["test_rmse"], color=colors, alpha=0.9)
    axes[0].invert_yaxis()
    axes[0].set_title("Test Seti RMSE (Düşük = Daha İyi)", fontweight="bold")
    axes[0].set_xlabel("RMSE (Döngü)")
    for bar, val in zip(bars0, df_sorted["test_rmse"]):
        axes[0].text(val + 0.25, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontweight="bold")
    axes[0].set_xlim(0, df_sorted["test_rmse"].max() * 1.18)

    # NASA Asimetrik Skor
    bars1 = axes[1].barh(df_sorted["display_name"], df_sorted["test_nasa_score"], color=colors, alpha=0.9)
    axes[1].invert_yaxis()
    axes[1].set_title("NASA PHM08 Asimetrik Skor (Düşük = Daha İyi)", fontweight="bold")
    axes[1].set_xlabel("Toplam Ceza Skoru (Geç Tahmin Ağır Cezalı)")
    for bar, val in zip(bars1, df_sorted["test_nasa_score"]):
        axes[1].text(
            val + df_sorted["test_nasa_score"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}",
            va="center",
            fontweight="bold",
        )
    axes[1].set_xlim(0, df_sorted["test_nasa_score"].max() * 1.2)

    # Kategori lejantı
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for col in cat_palette.values()]
    fig.legend(handles, list(cat_palette.keys()), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("NASA C-MAPSS FD001 — 6 Modelin Adil Test Kıyaslaması (100 Test Motoru)", fontweight="bold", y=1.08)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_actual_vs_predicted(
    comp_df: pd.DataFrame,
    preds_last: pd.DataFrame,
    out_path: str,
) -> None:
    # Her kategoriden en iyi 1 model seç (Baseline, Tabular Ana Model, Derin Öğrenme)
    chosen_rows = []
    for cat in ("Baseline", "Tabular Ana Model", "Derin Öğrenme (PyTorch)"):
        sub = comp_df[comp_df["category"] == cat].sort_values("test_rmse")
        if not sub.empty:
            chosen_rows.append(sub.iloc[0])

    fig, axes = plt.subplots(1, len(chosen_rows), figsize=(5.2 * len(chosen_rows), 5.0))
    if len(chosen_rows) == 1:
        axes = [axes]

    y_true = preds_last["rul_true"].to_numpy()
    lim = max(float(y_true.max()), 145.0) + 5.0

    for ax, row in zip(axes, chosen_rows):
        key = row["model_key"]
        y_pred = preds_last[f"pred_{key}"].to_numpy()
        late_mask = y_pred > y_true

        ax.fill_between([0, lim], [0, lim], [lim, lim], color="#fee2e2", alpha=0.35, label="Geç Tahmin (Riskli)")
        ax.fill_between([0, lim], [0, 0], [0, lim], color="#dcfce7", alpha=0.35, label="Erken Tahmin (Güvenli)")
        ax.plot([0, lim], [0, lim], "k--", linewidth=1.2, alpha=0.8)
        ax.scatter(y_true[~late_mask], y_pred[~late_mask], c="#059669", s=34, alpha=0.85, edgecolors="white", linewidth=0.5)
        ax.scatter(y_true[late_mask], y_pred[late_mask], c="#dc2626", s=34, alpha=0.85, edgecolors="white", linewidth=0.5)

        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(
            f"{row['display_name']}\nRMSE: {row['test_rmse']:.2f} | NASA: {row['test_nasa_score']:.0f}",
            fontweight="bold",
            fontsize=10,
        )
        ax.set_xlabel("Gerçek Kalan Ömür (RUL)")
        ax.set_ylabel("Tahmin Edilen RUL")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Kategori Liderleri: Gerçek vs. Tahmin Edilen RUL Dağılımı", fontweight="bold", y=1.09)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_error_asymmetry(comp_df: pd.DataFrame, preds_last: pd.DataFrame, out_path: str) -> None:
    df_sorted = comp_df.sort_values("test_rmse", ascending=True)
    long_rows = []
    y_true = preds_last["rul_true"].to_numpy()
    for _, row in df_sorted.iterrows():
        diff = preds_last[f"pred_{row['model_key']}"].to_numpy() - y_true
        for d in diff:
            long_rows.append({"Model": row["display_name"], "Hata (Tahmin - Gerçek)": float(d)})
    err_df = pd.DataFrame(long_rows)

    fig, ax = plt.subplots(figsize=(12, 5.2))
    sns.boxplot(
        data=err_df,
        y="Model",
        x="Hata (Tahmin - Gerçek)",
        hue="Model",
        palette="viridis",
        legend=False,
        width=0.55,
        ax=ax,
    )
    ax.axvline(0.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Sıfır Hata")
    ax.axvspan(0, err_df["Hata (Tahmin - Gerçek)"].max() + 5, color="#fee2e2", alpha=0.2, label="Geç Tahmin Bölgesi (+)")
    ax.axvspan(err_df["Hata (Tahmin - Gerçek)"].min() - 5, 0, color="#dcfce7", alpha=0.2, label="Erken Tahmin Bölgesi (-)")
    ax.set_title("Model Bazlı Tahmin Hatası Dağılımı (d = Tahmin - Gerçek RUL)", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_trajectories(
    best_tabular_key: str,
    best_tabular_name: str,
    best_deep_key: str,
    best_deep_name: str,
    preds_last: pd.DataFrame,
    preds_traj: pd.DataFrame,
    out_path: str,
) -> None:
    # 4 farklı sağlık seviyesinden temsili test motorları seç (en uzun gözlemlere öncelik ver)
    candidates = preds_last[preds_last["max_cycle"] >= 100].copy()
    if len(candidates) < 4:
        candidates = preds_last.copy()

    targets = [15, 45, 80, 120]
    selected_units: List[int] = []
    for t_rul in targets:
        rem = candidates[~candidates[ID_COL].isin(selected_units)]
        idx = (rem["rul_true"] - t_rul).abs().idxmin()
        selected_units.append(int(rem.loc[idx, ID_COL]))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    for ax, uid in zip(axes.ravel(), selected_units):
        sub = preds_traj[preds_traj[ID_COL] == uid].sort_values(CYCLE_COL)
        true_last = float(preds_last.loc[preds_last[ID_COL] == uid, "rul_true"].iloc[0])

        ax.plot(sub[CYCLE_COL], np.minimum(sub["rul_true_cycle"], 125.0), "k--", linewidth=2.0, label="Gerçek RUL (≤125 kırpılmış)")
        ax.plot(sub[CYCLE_COL], sub[f"pred_{best_tabular_key}"], color="#2563eb", linewidth=2.0, label=best_tabular_name)
        ax.plot(sub[CYCLE_COL], sub[f"pred_{best_deep_key}"], color="#7c3aed", linewidth=2.0, alpha=0.9, label=best_deep_name)
        ax.axhline(30, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.7, label="Kritik Eşik (30 döngü)")
        ax.set_title(f"Test Motoru #{uid} — Son Gözlemde Gerçek RUL: {true_last:.0f} döngü", fontweight="bold")
        ax.set_xlabel("Çalışma Döngüsü (Cycle)")
        ax.set_ylabel("Kalan Faydalı Ömür (RUL)")
        ax.set_ylim(-5, 145)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        "Seçilmiş Test Motorlarında Yaşam Döngüsü Boyunca RUL Tahmin Yörüngeleri",
        fontweight="bold",
        y=1.05,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_evaluation() -> Dict[str, object]:
    """Tabular ve derin öğrenme sonuçlarını birleştirir, kıyaslar ve raporlar."""
    tabular_res = json.loads((MODELS_DIR / "tabular_results.json").read_text(encoding="utf-8"))
    deep_res = json.loads((MODELS_DIR / "deep_results.json").read_text(encoding="utf-8"))
    all_res = {**tabular_res, **deep_res}

    tab_last = pd.read_parquet(MODELS_DIR / "test_last_preds_tabular.parquet")
    deep_last = pd.read_parquet(MODELS_DIR / "test_last_preds_deep.parquet")
    preds_last = tab_last.merge(
        deep_last.drop(columns=["max_cycle", "rul_true"]), on=ID_COL, how="inner"
    )

    tab_traj = pd.read_parquet(MODELS_DIR / "test_traj_preds_tabular.parquet")
    deep_traj = pd.read_parquet(MODELS_DIR / "test_traj_preds_deep.parquet")
    preds_traj = tab_traj.merge(
        deep_traj.drop(columns=["rul_true_cycle"]), on=[ID_COL, CYCLE_COL], how="inner"
    )

    rows = []
    for key, info in all_res.items():
        cv_m = info["cv_metrics"]
        te_m = info["test_metrics"]
        rows.append(
            {
                "model_key": key,
                "display_name": info["display_name"],
                "category": info["category"],
                "cv_rmse": cv_m["rmse"],
                "cv_mae": cv_m["mae"],
                "test_rmse": te_m["rmse"],
                "test_mae": te_m["mae"],
                "test_r2": te_m["r2"],
                "test_nasa_score": te_m["nasa_score"],
                "early_rate_pct": te_m["early_rate_pct"],
                "late_rate_pct": te_m["late_rate_pct"],
                "mean_bias": te_m["mean_bias"],
                "max_late_error": te_m["max_late_error"],
                "train_seconds": info["train_seconds"],
            }
        )

    comp_df = pd.DataFrame(rows).sort_values("test_rmse", ascending=True).reset_index(drop=True)

    best_overall = comp_df.iloc[0].to_dict()
    best_nasa = comp_df.sort_values("test_nasa_score", ascending=True).iloc[0].to_dict()
    best_tree = (
        comp_df[comp_df["model_key"].isin(["lightgbm", "xgboost"])]
        .sort_values("test_rmse", ascending=True)
        .iloc[0]
        .to_dict()
    )
    best_deep = (
        comp_df[comp_df["category"] == "Derin Öğrenme (PyTorch)"]
        .sort_values("test_rmse", ascending=True)
        .iloc[0]
        .to_dict()
    )

    # Grafikler
    _plot_model_comparison(comp_df, str(FIGURES_DIR / "05_model_comparison_metrics.png"))
    _plot_actual_vs_predicted(comp_df, preds_last, str(FIGURES_DIR / "06_actual_vs_predicted_rul.png"))
    _plot_error_asymmetry(comp_df, preds_last, str(FIGURES_DIR / "07_error_distribution_asymmetry.png"))
    _plot_trajectories(
        best_tabular_key=str(best_tree["model_key"]),
        best_tabular_name=str(best_tree["display_name"]),
        best_deep_key=str(best_deep["model_key"]),
        best_deep_name=str(best_deep["display_name"]),
        preds_last=preds_last,
        preds_traj=preds_traj,
        out_path=str(FIGURES_DIR / "08_engine_rul_trajectories.png"),
    )

    # Birleştirilmiş tahminler & özet dosyaları
    preds_last.to_parquet(MODELS_DIR / "test_last_preds_all.parquet", index=False)
    preds_traj.to_parquet(MODELS_DIR / "test_traj_preds_all.parquet", index=False)
    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8")

    summary: Dict[str, object] = {
        "best_overall_rmse": best_overall,
        "best_overall_nasa": best_nasa,
        "best_tree_model": best_tree,
        "best_deep_model": best_deep,
        "models": comp_df.to_dict(orient="records"),
    }
    (MODELS_DIR / "comparison_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n================ MODEL KIYASLAMA TABLOSU (100 TEST MOTORU) ================")
    print(
        comp_df[
            ["display_name", "cv_rmse", "test_rmse", "test_mae", "test_r2", "test_nasa_score", "late_rate_pct"]
        ].to_string(index=False)
    )
    print(f"\n[EVAL] En iyi RMSE modeli  : {best_overall['display_name']} (RMSE={best_overall['test_rmse']:.2f})")
    print(f"[EVAL] En iyi NASA modeli  : {best_nasa['display_name']} (NASA={best_nasa['test_nasa_score']:.1f})")
    print(f"[EVAL] XAI için en iyi ağaç: {best_tree['display_name']} (RMSE={best_tree['test_rmse']:.2f})")
    return summary


if __name__ == "__main__":
    run_evaluation()
