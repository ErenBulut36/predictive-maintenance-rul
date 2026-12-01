"""Keşifçi Veri Analizi (EDA), sabit/gürültülü sensör eleme ve görselleştirme modülü."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CYCLE_COL,
    DEFAULT_SUBSET,
    FIGURES_DIR,
    ID_COL,
    NEAR_CONSTANT_STD_THRESHOLD,
    OP_SETTING_COLS,
    REPORTS_DIR,
    SENSOR_COLS,
    SENSOR_METADATA,
    format_sensor_label,
)
from src.data_loader import load_cmapss

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def analyze_sensors(train_df: pd.DataFrame) -> pd.DataFrame:
    """Tüm sensör ve operasyonel ayarlar için istatistik ve RUL korelasyonu hesaplar."""
    rows = []
    for col in OP_SETTING_COLS + SENSOR_COLS:
        series = train_df[col]
        std = float(series.std())
        nunique = int(series.nunique())
        if std > 1e-12:
            spearman_rul = float(series.corr(train_df["rul"], method="spearman"))
            pearson_rul = float(series.corr(train_df["rul"], method="pearson"))
        else:
            spearman_rul = 0.0
            pearson_rul = 0.0

        is_sensor = col in SENSOR_METADATA
        meta = SENSOR_METADATA.get(col, {})
        rows.append(
            {
                "column": col,
                "type": "sensor" if is_sensor else "op_setting",
                "code": meta.get("code", col),
                "name_tr": meta.get("name_tr", col),
                "unit": meta.get("unit", "-"),
                "mean": round(float(series.mean()), 5),
                "std": round(std, 6),
                "min": round(float(series.min()), 5),
                "max": round(float(series.max()), 5),
                "nunique": nunique,
                "spearman_rul": round(spearman_rul, 4),
                "pearson_rul": round(pearson_rul, 4),
                "abs_spearman": round(abs(spearman_rul), 4),
            }
        )

    stats_df = pd.DataFrame(rows)
    return stats_df


def select_informative_columns(
    train_df: pd.DataFrame,
    std_threshold: float = NEAR_CONSTANT_STD_THRESHOLD,
    low_card_corr_threshold: float = 0.15,
) -> Tuple[List[str], List[str], List[str], pd.DataFrame]:
    """Sabit, sıfır-varyanslı veya bilgisiz (gürültülü ikili) sütunları eler.

    Returns:
        (selected_sensors, selected_op_settings, dropped_columns, stats_df)
    """
    stats_df = analyze_sensors(train_df)
    dropped: List[str] = []
    reasons: List[str] = []

    for _, row in stats_df.iterrows():
        col = str(row["column"])
        if row["std"] <= std_threshold or row["nunique"] <= 1:
            dropped.append(col)
            reasons.append("Sabit / sıfır varyans")
        elif row["nunique"] <= 2 and row["abs_spearman"] < low_card_corr_threshold:
            dropped.append(col)
            reasons.append("Yalnızca 2 tekil değer ve çok zayıf RUL korelasyonu")
        elif col in OP_SETTING_COLS and row["abs_spearman"] < 0.05 and row["std"] < 0.01:
            dropped.append(col)
            reasons.append("Tek çalışma koşulu — gürültü düzeyinde operasyonel ayar")
        else:
            reasons.append("Tutuldu (bilgi taşıyıcı)")

    stats_df["decision"] = reasons
    selected_sensors = [c for c in SENSOR_COLS if c not in dropped]
    selected_ops = [c for c in OP_SETTING_COLS if c not in dropped]
    return selected_sensors, selected_ops, dropped, stats_df


def _plot_lifetime_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    train_max = train_df.groupby(ID_COL)[CYCLE_COL].max()
    test_max = test_df.groupby(ID_COL)[CYCLE_COL].max()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(train_max, bins=20, kde=True, color="#2563eb", ax=axes[0])
    axes[0].axvline(train_max.mean(), color="#dc2626", linestyle="--", label=f"Ortalama: {train_max.mean():.1f}")
    axes[0].axvline(train_max.median(), color="#16a34a", linestyle=":", label=f"Medyan: {train_max.median():.1f}")
    axes[0].set_title("Eğitim Motorları Toplam Ömür Dağılımı (Arızaya Kadar)")
    axes[0].set_xlabel("Toplam Döngü Sayısı")
    axes[0].set_ylabel("Motor Sayısı")
    axes[0].legend()

    sns.histplot(test_max, bins=20, kde=True, color="#0ea5e9", ax=axes[1])
    axes[1].axvline(test_max.mean(), color="#dc2626", linestyle="--", label=f"Ortalama: {test_max.mean():.1f}")
    axes[1].set_title("Test Motorları Gözlemlenen Döngü Uzunluğu")
    axes[1].set_xlabel("Gözlemlenen Son Döngü")
    axes[1].set_ylabel("Motor Sayısı")
    axes[1].legend()

    fig.suptitle("NASA C-MAPSS FD001 — Motor Ömür ve Gözlem Uzunluğu Analizi", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_sensor_correlations(stats_df: pd.DataFrame, selected_sensors: List[str], out_path: Path) -> None:
    sub = stats_df[stats_df["column"].isin(selected_sensors)].copy()
    sub = sub.sort_values("spearman_rul", ascending=True)
    sub["label"] = sub["column"].map(lambda c: f"{c.upper()} ({SENSOR_METADATA[c]['code']} — {SENSOR_METADATA[c]['name_tr']})")
    colors = ["#ef4444" if v < 0 else "#10b981" for v in sub["spearman_rul"]]

    fig, ax = plt.subplots(figsize=(11, 6.2))
    bars = ax.barh(sub["label"], sub["spearman_rul"], color=colors, alpha=0.88)
    ax.axvline(0, color="#334155", linewidth=1)
    ax.set_xlim(-1.0, 1.0)
    ax.set_title("Bilgi Taşıyan Sensörlerin Kalan Faydalı Ömür (RUL) ile Spearman Korelasyonu", fontweight="bold")
    ax.set_xlabel("Spearman Korelasyon Katsayısı (Negatif = Arızaya Yaklaştıkça Yükselen Sensör)")
    for bar, val in zip(bars, sub["spearman_rul"]):
        offset = 0.02 if val >= 0 else -0.02
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}", va="center", ha=ha, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_degradation_trends(
    train_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    selected_sensors: List[str],
    out_path: Path,
) -> None:
    top_sensors = (
        stats_df[stats_df["column"].isin(selected_sensors)]
        .sort_values("abs_spearman", ascending=False)["column"]
        .head(6)
        .tolist()
    )
    sample_units = [1, 5, 17, 42, 80]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    palette = sns.color_palette("tab10", len(sample_units))

    for ax, sensor in zip(axes.ravel(), top_sensors):
        for color, uid in zip(palette, sample_units):
            u_df = train_df[train_df[ID_COL] == uid].sort_values(CYCLE_COL)
            # RUL eksenini sağa doğru azalacak biçimde çiz (sol: yeni motor -> sağ: arıza anı)
            smooth = u_df[sensor].rolling(window=10, min_periods=1).mean()
            ax.plot(u_df["rul_raw"], u_df[sensor], color=color, alpha=0.18, linewidth=0.9)
            ax.plot(u_df["rul_raw"], smooth, color=color, linewidth=1.8, label=f"Motor #{uid}")
        ax.invert_xaxis()
        ax.set_title(format_sensor_label(sensor), fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Kalan Faydalı Ömür (RUL — Döngü)")
        ax.set_ylabel(SENSOR_METADATA[sensor]["unit"])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(sample_units), bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "En Kritik 6 Sensörde Arızaya Doğru Bozulma Eğrileri (Soldan Sağa Arızaya Yaklaşım)",
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(train_df: pd.DataFrame, selected_sensors: List[str], out_path: Path) -> None:
    cols = selected_sensors + ["rul"]
    corr = train_df[cols].corr(method="spearman")
    labels = [f"{c.upper()} ({SENSOR_METADATA[c]['code']})" if c in SENSOR_METADATA else "RUL" for c in cols]
    corr.index = labels
    corr.columns = labels

    fig, ax = plt.subplots(figsize=(12, 9.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        linewidths=0.4,
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.set_title("Bilgi Taşıyan Sensörler ve RUL Arasındaki Spearman Korelasyon Matrisi", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_eda(subset: str = DEFAULT_SUBSET) -> Dict[str, object]:
    """Tam EDA akışını çalıştırır, görselleri ve JSON özetini kaydeder."""
    train_df, test_df, y_test = load_cmapss(subset=subset)
    selected_sensors, selected_ops, dropped, stats_df = select_informative_columns(train_df)

    _plot_lifetime_distribution(train_df, test_df, FIGURES_DIR / "01_engine_lifetime_distribution.png")
    _plot_sensor_correlations(stats_df, selected_sensors, FIGURES_DIR / "02_sensor_rul_correlations.png")
    _plot_degradation_trends(train_df, stats_df, selected_sensors, FIGURES_DIR / "03_sensor_degradation_trends.png")
    _plot_correlation_heatmap(train_df, selected_sensors, FIGURES_DIR / "04_sensor_correlation_heatmap.png")

    train_lifetimes = train_df.groupby(ID_COL)[CYCLE_COL].max()
    test_lengths = test_df.groupby(ID_COL)[CYCLE_COL].max()

    summary: Dict[str, object] = {
        "subset": subset,
        "train_rows": int(len(train_df)),
        "train_engines": int(train_df[ID_COL].nunique()),
        "test_rows": int(len(test_df)),
        "test_engines": int(test_df[ID_COL].nunique()),
        "train_lifetime_min": int(train_lifetimes.min()),
        "train_lifetime_median": float(train_lifetimes.median()),
        "train_lifetime_mean": round(float(train_lifetimes.mean()), 2),
        "train_lifetime_max": int(train_lifetimes.max()),
        "test_length_min": int(test_lengths.min()),
        "test_length_max": int(test_lengths.max()),
        "test_true_rul_min": float(y_test["rul_true"].min()),
        "test_true_rul_median": float(y_test["rul_true"].median()),
        "test_true_rul_max": float(y_test["rul_true"].max()),
        "selected_sensors": selected_sensors,
        "selected_op_settings": selected_ops,
        "dropped_columns": dropped,
        "sensor_stats": stats_df.to_dict(orient="records"),
    }

    summary_path = REPORTS_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    stats_df.to_csv(REPORTS_DIR / "sensor_stats.csv", index=False, encoding="utf-8")

    print(f"[EDA] Tamamlandı -> {summary_path}")
    print(f"[EDA] Seçilen sensörler ({len(selected_sensors)}): {selected_sensors}")
    print(f"[EDA] Elenen sütunlar   ({len(dropped)}): {dropped}")
    return summary


if __name__ == "__main__":
    run_eda(DEFAULT_SUBSET)
