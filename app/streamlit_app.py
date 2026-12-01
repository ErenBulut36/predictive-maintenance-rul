"""Kestirimci Bakım (Predictive Maintenance) ve Kalan Faydalı Ömür (RUL) — Streamlit Kokpiti."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CYCLE_COL,
    DEFAULT_SUBSET,
    FIGURES_DIR,
    ID_COL,
    MODELS_DIR,
    REPORTS_DIR,
    RISK_THRESHOLDS,
    SENSOR_METADATA,
    format_sensor_label,
)
from src.data_loader import load_cmapss, parse_uploaded_sensor_file
from src.inference import RULPredictor

st.set_page_config(
    page_title="Turbofan Kestirimci Bakım & RUL Kokpiti",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .risk-banner {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .diag-card {
        background-color: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 0.75rem;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_predictor() -> RULPredictor:
    return RULPredictor(MODELS_DIR)


@st.cache_data
def load_demo_data():
    _, test_df, y_test = load_cmapss(DEFAULT_SUBSET)
    preds_last = pd.read_parquet(MODELS_DIR / "test_last_preds_all.parquet")
    comp = json.loads((MODELS_DIR / "comparison_results.json").read_text(encoding="utf-8"))
    shap_summary_path = REPORTS_DIR / "shap_summary.json"
    shap_summary = (
        json.loads(shap_summary_path.read_text(encoding="utf-8"))
        if shap_summary_path.exists()
        else None
    )
    return test_df, y_test, preds_last, comp, shap_summary


def build_rul_gauge(rul_val: float, risk_color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=rul_val,
            number={"suffix": " döngü", "font": {"size": 36}},
            title={"text": "Tahmini Kalan Faydalı Ömür (RUL)", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 140], "tickwidth": 1},
                "bar": {"color": risk_color, "thickness": 0.35},
                "steps": [
                    {"range": [0, RISK_THRESHOLDS["critical"]], "color": "rgba(239, 68, 68, 0.25)"},
                    {
                        "range": [RISK_THRESHOLDS["critical"], RISK_THRESHOLDS["warning"]],
                        "color": "rgba(245, 158, 11, 0.25)",
                    },
                    {"range": [RISK_THRESHOLDS["warning"], 140], "color": "rgba(16, 185, 129, 0.22)"},
                ],
                "threshold": {
                    "line": {"color": "#ef4444", "width": 3},
                    "thickness": 0.85,
                    "value": RISK_THRESHOLDS["critical"],
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=45, b=10))
    return fig


def build_trajectory_chart(
    traj_df: pd.DataFrame,
    target_cycle: int,
    true_cycle_df: pd.DataFrame | None = None,
    show_true: bool = False,
) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=RISK_THRESHOLDS["critical"], fillcolor="#ef4444", opacity=0.10, line_width=0)
    fig.add_hrect(
        y0=RISK_THRESHOLDS["critical"],
        y1=RISK_THRESHOLDS["warning"],
        fillcolor="#f59e0b",
        opacity=0.08,
        line_width=0,
    )
    fig.add_hline(
        y=RISK_THRESHOLDS["critical"],
        line_dash="dot",
        line_color="#ef4444",
        annotation_text="Kritik Eşik (30)",
    )
    fig.add_hline(
        y=RISK_THRESHOLDS["warning"],
        line_dash="dot",
        line_color="#f59e0b",
        annotation_text="Uyarı Eşiği (60)",
    )

    fig.add_trace(
        go.Scatter(
            x=traj_df["cycle"],
            y=traj_df["predicted_rul"],
            mode="lines",
            name="Tahmini RUL",
            line=dict(color="#3b82f6", width=3),
        )
    )

    if show_true and true_cycle_df is not None and "rul_true_cycle" in true_cycle_df.columns:
        fig.add_trace(
            go.Scatter(
                x=true_cycle_df[CYCLE_COL],
                y=np.minimum(true_cycle_df["rul_true_cycle"], 125.0),
                mode="lines",
                name="Gerçek RUL (≤125)",
                line=dict(color="#10b981", width=2, dash="dash"),
            )
        )

    sel_row = traj_df[traj_df["cycle"] == target_cycle]
    if not sel_row.empty:
        fig.add_trace(
            go.Scatter(
                x=sel_row["cycle"],
                y=sel_row["predicted_rul"],
                mode="markers",
                name=f"İncelenen Döngü ({target_cycle})",
                marker=dict(size=12, color="#f43f5e", line=dict(width=2, color="white")),
            )
        )

    fig.update_layout(
        title="Çalışma Döngüsü Boyunca RUL Tahmin Eğrisi",
        xaxis_title="Çalışma Döngüsü (Cycle)",
        yaxis_title="Kalan Faydalı Ömür (RUL)",
        yaxis=dict(range=[0, 145]),
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_shap_bar_chart(shap_dict: Dict[str, object]) -> go.Figure:
    contribs: List[Dict[str, object]] = list(shap_dict["all_contributions"])[:10]  # type: ignore[arg-type]
    contribs_rev = list(reversed(contribs))
    labels = [str(c["label"]) for c in contribs_rev]
    values = [float(c["shap_cycles"]) for c in contribs_rev]
    colors = ["#ef4444" if v < 0 else "#10b981" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f} döngü" for v in values],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#94a3b8")
    span = max(abs(min(values, default=-5.0)), abs(max(values, default=5.0)), 5.0)
    fig.update_layout(
        title=(
            f"Sensör Bazlı SHAP Katkısı "
            f"(Taban: {shap_dict['base_value']} → Tahmin: {shap_dict['predicted_rul']} döngü)"
        ),
        xaxis_title="Kalan Ömre Net Etki (SHAP — Döngü)",
        xaxis=dict(range=[-span * 1.35, span * 1.35]),
        height=440,
        margin=dict(l=20, r=30, t=50, b=30),
    )
    return fig


def main() -> None:
    predictor = load_predictor()
    test_df, y_test, preds_last, comp, shap_summary = load_demo_data()

    st.title("✈️ Turbofan Kestirimci Bakım & Kalan Faydalı Ömür (RUL) Kokpiti")
    st.caption(
        "NASA C-MAPSS FD001 • Zaman Serisi Özellik Mühendisliği • "
        "Tabular (LightGBM/XGBoost) & PyTorch GPU (1D-CNN/Bi-LSTM) • SHAP Açıklanabilir Yapay Zeka"
    )

    # ---------------- SIDEBAR ----------------
    st.sidebar.header("⚙️ İzleme ve Model Ayarları")
    source_mode = st.sidebar.radio(
        "Veri Kaynağı",
        ["Hazır NASA Test Motoru", "Özel Sensör Dosyası Yükle (CSV / TXT)"],
    )

    model_options = {m["model_key"]: f"{m['display_name']} (RMSE: {m['test_rmse']:.2f})" for m in comp["models"]}
    default_idx = list(model_options.keys()).index(predictor.best_overall_key)
    selected_model_key = st.sidebar.selectbox(
        "Tahmin Modeli",
        options=list(model_options.keys()),
        index=default_idx,
        format_func=lambda k: model_options[k],
    )

    is_builtin_test = source_mode == "Hazır NASA Test Motoru"
    engine_raw_df: pd.DataFrame | None = None
    true_rul_last: float | None = None
    show_true_overlay = False

    if is_builtin_test:
        risk_filter = st.sidebar.selectbox(
            "Test Motoru Sağlık Filtresi",
            ["Tümü (100 Motor)", "Kritik (Gerçek RUL < 30)", "Uyarı (30–60)", "Normal (> 60)"],
        )
        filtered = y_test.copy()
        if risk_filter.startswith("Kritik"):
            filtered = filtered[filtered["rul_true"] < 30]
        elif risk_filter.startswith("Uyarı"):
            filtered = filtered[(filtered["rul_true"] >= 30) & (filtered["rul_true"] < 60)]
        elif risk_filter.startswith("Normal"):
            filtered = filtered[filtered["rul_true"] >= 60]

        filtered = filtered.sort_values("rul_true", ascending=True)
        unit_choices = filtered[ID_COL].astype(int).tolist()
        unit_label_map = {
            int(r[ID_COL]): f"Motor #{int(r[ID_COL])} ({int(r['max_cycle'])} döngü | Gerçek RUL: {int(r['rul_true'])})"
            for _, r in filtered.iterrows()
        }
        selected_uid = st.sidebar.selectbox(
            "İncelenecek Motor",
            options=unit_choices,
            format_func=lambda u: unit_label_map[u],
        )
        engine_raw_df = test_df[test_df[ID_COL] == selected_uid].copy()
        true_rul_last = float(y_test.loc[y_test[ID_COL] == selected_uid, "rul_true"].iloc[0])
        show_true_overlay = st.sidebar.checkbox("Gerçek RUL Eğrisini Göster (Doğrulama)", value=True)

        # Örnek CSV indirme (kullanıcı kendi testini kolayca yükleyebilsin)
        sample_csv = engine_raw_df.drop(columns=["rul_true_cycle"], errors="ignore").to_csv(index=False).encode("utf-8")
        st.sidebar.download_button(
            label=f"📥 Motor #{selected_uid} Örnek CSV İndir",
            data=sample_csv,
            file_name=f"turbofan_motor_{selected_uid}.csv",
            mime="text/csv",
        )
    else:
        uploaded = st.sidebar.file_uploader(
            "Sensör Kaydı Yükle (.csv veya ham NASA .txt)",
            type=["csv", "txt"],
            help="26 sütunlu NASA C-MAPSS formatı veya başlık satırlı CSV dosyası desteklenir.",
        )
        if uploaded is not None:
            try:
                parsed_df = parse_uploaded_sensor_file(uploaded.getvalue())
                units_in_file = sorted(parsed_df[ID_COL].unique().tolist())
                chosen_u = (
                    st.sidebar.selectbox("Dosyadaki Motor ID", options=units_in_file)
                    if len(units_in_file) > 1
                    else units_in_file[0]
                )
                engine_raw_df = parsed_df[parsed_df[ID_COL] == chosen_u].copy()
                st.sidebar.success(f"Motor #{chosen_u} yüklendi ({len(engine_raw_df)} döngü).")
            except Exception as exc:
                st.sidebar.error(f"Dosya okunamadı: {exc}")
        else:
            st.info(
                "Sol panelden bir sensör dosyası (.csv / .txt) yükleyin veya 'Hazır NASA Test Motoru' "
                "seçeneğiyle örnek CSV indirip hemen test edin."
            )
            return

    assert engine_raw_df is not None
    min_cyc = int(engine_raw_df[CYCLE_COL].min())
    max_cyc = int(engine_raw_df[CYCLE_COL].max())
    target_cycle = st.sidebar.slider(
        "İncelenecek Gözlem Döngüsü (Zaman Yolculuğu)",
        min_value=min_cyc,
        max_value=max_cyc,
        value=max_cyc,
        help="Motorun geçmiş herhangi bir döngüsündeki RUL tahminini ve SHAP sensör kök nedenini görün.",
    )

    # Canlı çıkarım (RUL + SHAP)
    with st.spinner("Zaman serisi özellikleri çıkarılıyor ve RUL + SHAP analizi hesaplanıyor..."):
        result = predictor.predict_engine(
            engine_raw_df,
            model_key=selected_model_key,
            include_shap=True,
            target_cycle=target_cycle,
        )

    risk = result["risk"]
    traj_df = pd.DataFrame(result["trajectory"])
    shap_info = result["shap"]

    # ---------------- SEKMELER ----------------
    tab1, tab2, tab3 = st.tabs(
        [
            "📊 Canlı Motor İzleme & RUL",
            "🔍 Açıklanabilir Yapay Zeka (SHAP Tanı)",
            "🏆 Model Kıyaslama Laboratuvarı & EDA",
        ]
    )

    # === TAB 1: CANLI MOTOR İZLEME ===
    with tab1:
        st.markdown(
            f"""
            <div class="risk-banner" style="background-color: {risk['color']}20; border-left-color: {risk['color']};">
                <strong style="font-size: 1.1rem;">{risk['badge_emoji']} BAKIM RİSK DURUMU: {risk['level']}</strong><br/>
                <span>{risk['action_tr']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Tahmini Kalan Ömür (RUL)", f"{result['predicted_rul']:.1f} döngü")
        k2.metric("İncelenen Döngü / Toplam", f"{result['target_cycle']} / {max_cyc}")
        k3.metric("Aktif Model", selected_model_key.upper())
        if is_builtin_test and true_rul_last is not None:
            true_at_cycle = float(
                engine_raw_df.loc[engine_raw_df[CYCLE_COL] == target_cycle, "rul_true_cycle"].iloc[0]
            )
            err = result["predicted_rul"] - true_at_cycle
            k4.metric("Gerçek RUL (Hata)", f"{true_at_cycle:.0f} döngü", delta=f"{err:+.1f} döngü", delta_color="inverse")
        else:
            k4.metric("Risk Sınıfı", risk["level"])

        c_left, c_right = st.columns([1.0, 1.85])
        with c_left:
            st.plotly_chart(build_rul_gauge(float(result["predicted_rul"]), str(risk["color"])), width="stretch")
        with c_right:
            st.plotly_chart(
                build_trajectory_chart(
                    traj_df,
                    target_cycle=target_cycle,
                    true_cycle_df=engine_raw_df if is_builtin_test else None,
                    show_true=show_true_overlay,
                ),
                width="stretch",
            )

        st.subheader("📈 Kritik Sensör Zaman Serisi Trendleri")
        default_sensors = [s for s in ("s11", "s4", "s12", "s7") if s in predictor.selected_sensors]
        chosen_sensors = st.multiselect(
            "İzlenecek Sensörleri Seçin",
            options=predictor.selected_sensors,
            default=default_sensors,
            format_func=format_sensor_label,
        )
        if chosen_sensors:
            cols_per_row = 2
            for start in range(0, len(chosen_sensors), cols_per_row):
                row_cols = st.columns(cols_per_row)
                for col_ui, sensor in zip(row_cols, chosen_sensors[start : start + cols_per_row]):
                    s_vals = engine_raw_df[sensor]
                    ema_vals = s_vals.ewm(span=5, adjust=False).mean()
                    s_fig = go.Figure()
                    s_fig.add_trace(
                        go.Scatter(
                            x=engine_raw_df[CYCLE_COL],
                            y=s_vals,
                            mode="lines",
                            name="Ham Ölçüm",
                            line=dict(color="rgba(148, 163, 184, 0.45)", width=1.2),
                        )
                    )
                    s_fig.add_trace(
                        go.Scatter(
                            x=engine_raw_df[CYCLE_COL],
                            y=ema_vals,
                            mode="lines",
                            name="EMA-5 Trend",
                            line=dict(color="#0ea5e9", width=2.5),
                        )
                    )
                    s_fig.add_vline(x=target_cycle, line_dash="dash", line_color="#f43f5e")
                    s_fig.update_layout(
                        title=format_sensor_label(sensor),
                        xaxis_title="Döngü",
                        yaxis_title=SENSOR_METADATA[sensor]["unit"],
                        height=265,
                        margin=dict(l=15, r=15, t=40, b=20),
                        showlegend=False,
                    )
                    col_ui.plotly_chart(s_fig, width="stretch")

    # === TAB 2: SHAP KÖK NEDEN ANALİZİ ===
    with tab2:
        st.subheader(f"🔍 Motor #{result['unit_id']} — Döngü {target_cycle} İçin Lokal SHAP Kök Neden Raporu")
        if shap_info is not None:
            st.caption(
                f"Açıklayıcı Motor: TreeSHAP ({str(shap_info.get('xai_model_key', '')).upper()}) • "
                f"Taban RUL: {shap_info['base_value']} döngü → Tahmini RUL: {shap_info['predicted_rul']} döngü"
            )
            col_diag, col_chart = st.columns([1.05, 1.35])
            with col_diag:
                st.markdown("#### 🚨 Ömrü Kısaltan Başlıca Bozulma Tetikleyicileri")
                for line in shap_info["diagnostic_lines"]:
                    st.markdown(f'<div class="diag-card">🔻 {line}</div>', unsafe_allow_html=True)

                if shap_info["protective_lines"]:
                    st.markdown("#### 🛡️ Ömrü Destekleyen Sağlıklı Sinyaller")
                    for line in shap_info["protective_lines"]:
                        st.markdown(f'<div class="diag-card">✅ {line}</div>', unsafe_allow_html=True)

            with col_chart:
                st.plotly_chart(build_shap_bar_chart(shap_info), width="stretch")

        st.divider()
        st.subheader("🌍 Global SHAP Analizi (Tüm Test Filosu)")
        g1, g2 = st.columns(2)
        p_sensor = FIGURES_DIR / "10_shap_sensor_importance.png"
        p_beeswarm = FIGURES_DIR / "09_shap_global_beeswarm.png"
        if p_sensor.exists():
            g1.image(str(p_sensor), caption="Fiziksel Sensör Bazında Global |SHAP| Önemi", width="stretch")
        if p_beeswarm.exists():
            g2.image(str(p_beeswarm), caption="En Etkili 18 Özellik İçin SHAP Beeswarm Dağılımı", width="stretch")

    # === TAB 3: MODEL KIYASLAMA & EDA ===
    with tab3:
        st.subheader("🏆 6 Modelin NASA C-MAPSS FD001 Test Seti Kıyaslaması (100 Motor)")
        comp_df = pd.DataFrame(comp["models"])

        b1, b2, b3 = st.columns(3)
        best_rmse = comp["best_overall_rmse"]
        best_nasa = comp["best_overall_nasa"]
        best_deep = comp["best_deep_model"]
        b1.metric("En İyi RMSE Lideri", best_rmse["display_name"], f"RMSE: {best_rmse['test_rmse']:.2f}")
        b2.metric("En İyi NASA Asimetrik Skor", best_nasa["display_name"], f"Skor: {best_nasa['test_nasa_score']:.0f}")
        b3.metric("En İyi Derin Öğrenme (GPU)", best_deep["display_name"], f"RMSE: {best_deep['test_rmse']:.2f}")

        display_cols = {
            "display_name": "Model",
            "category": "Kategori",
            "cv_rmse": "5-Fold CV RMSE",
            "test_rmse": "Test RMSE",
            "test_mae": "Test MAE",
            "test_r2": "Test R²",
            "test_nasa_score": "NASA Skoru",
            "early_rate_pct": "Erken Tahmin (%)",
            "late_rate_pct": "Geç Tahmin (%)",
            "train_seconds": "Süre (sn)",
        }
        st.dataframe(
            comp_df[list(display_cols.keys())].rename(columns=display_cols),
            width="stretch",
            hide_index=True,
        )

        st.subheader("📉 Değerlendirme ve EDA Görselleri")
        gallery = [
            ("05_model_comparison_metrics.png", "Model Kıyaslama: RMSE ve NASA Asimetrik Skoru"),
            ("06_actual_vs_predicted_rul.png", "Gerçek vs. Tahmin RUL (Erken/Geç Risk Bölgeleri)"),
            ("08_engine_rul_trajectories.png", "Seçilmiş Motorların RUL Tahmin Yörüngeleri"),
            ("03_sensor_degradation_trends.png", "En Kritik 6 Sensörde Bozulma Eğrileri (EDA)"),
            ("02_sensor_rul_correlations.png", "Sensör - RUL Spearman Korelasyonları (EDA)"),
            ("04_sensor_correlation_heatmap.png", "Sensör Korelasyon Isı Haritası (EDA)"),
        ]
        for idx in range(0, len(gallery), 2):
            c1, c2 = st.columns(2)
            for col_ui, (fname, caption) in zip((c1, c2), gallery[idx : idx + 2]):
                fpath = FIGURES_DIR / fname
                if fpath.exists():
                    col_ui.image(str(fpath), caption=caption, width="stretch")


if __name__ == "__main__":
    main()
