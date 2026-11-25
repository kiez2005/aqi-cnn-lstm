"""
Ứng dụng Web Demo (Streamlit Dashboard) phục vụ bảo vệ Đồ án Học máy nâng cao:
"Dự báo chỉ số chất lượng không khí (AQI) và bụi mịn PM2.5 bằng mô hình học sâu lai CNN-LSTM & CNN-BiLSTM-Attention"
Chạy ứng dụng: streamlit run app.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.aqi_calculator import AQI_CATEGORIES, aqi_to_level
from src.models import CNNBiLSTMAttentionModel, CNNLSTMModel

st.set_page_config(
    page_title="Dự báo AQI & Bụi mịn PM2.5 - CNN-LSTM",
    page_icon="🌫️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RES_DIR, "figures")


def get_aqi_badge(aqi_val: float):
    for low, high, lvl, label, color in AQI_CATEGORIES:
        if aqi_val <= high:
            return label, color
    return AQI_CATEGORIES[-1][3], AQI_CATEGORIES[-1][4]


@st.cache_data
def load_results():
    comp_path = os.path.join(RES_DIR, "model_comparison.csv")
    ab_feat_path = os.path.join(RES_DIR, "ablation_features.csv")
    ab_hor_path = os.path.join(RES_DIR, "ablation_horizons.csv")
    imp_path = os.path.join(RES_DIR, "feature_importance.csv")
    pred_path = os.path.join(RES_DIR, "test_predictions.npz")
    sum_path = os.path.join(RES_DIR, "summary_report.json")

    df_comp = pd.read_csv(comp_path)
    df_ab_feat = pd.read_csv(ab_feat_path)
    df_ab_hor = pd.read_csv(ab_hor_path)
    df_imp = pd.read_csv(imp_path)
    preds_npz = dict(np.load(pred_path, allow_pickle=True))
    with open(sum_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    return df_comp, df_ab_feat, df_ab_hor, df_imp, preds_npz, summary


def main():
    st.title("🌫️ Hệ thống Dự báo Chỉ số AQI & Bụi mịn PM2.5 bằng Mô hình CNN-LSTM")
    st.caption(
        "**Đồ án Học máy nâng cao** | Bộ dữ liệu: **UCI Beijing Multi-Site Air-Quality (35.064 giờ × 22 đặc trưng Không gian - Thời gian)** | "
        "Mô hình đề xuất: **CNN-LSTM & Multi-Scale CNN-BiLSTM-Attention**"
    )

    if not os.path.exists(os.path.join(RES_DIR, "model_comparison.csv")):
        st.warning("Chưa có dữ liệu kết quả huấn luyện. Vui lòng chạy `python run_all_experiments.py` trước.")
        return

    df_comp, df_ab_feat, df_ab_hor, df_imp, preds_npz, summary = load_results()

    best_row = df_comp[df_comp["Model"] == "CNN-BiLSTM-Attention"].iloc[0]
    cnn_lstm_row = df_comp[df_comp["Model"] == "CNN-LSTM"].iloc[0]

    # Top KPI Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "PM2.5 RMSE (CNN-BiLSTM-Attention)",
        f"{best_row['PM2.5_RMSE']:.2f} µg/m³",
        f"R² = {best_row['PM2.5_R2']:.4f}",
    )
    c2.metric(
        "AQI RMSE (CNN-BiLSTM-Attention)",
        f"{best_row['AQI_RMSE']:.2f}",
        f"R² = {best_row['AQI_R2']:.4f}",
    )
    c3.metric(
        "Độ chính xác Cảnh báo AQI (6 mức)",
        f"{best_row['AQI_Category_Acc(%)']:.2f}%",
        f"F1 = {best_row['AQI_Category_F1(%)']:.2f}%",
    )
    c4.metric(
        "PM2.5 RMSE (CNN-LSTM Chuẩn)",
        f"{cnn_lstm_row['PM2.5_RMSE']:.2f} µg/m³",
        f"AQI Acc = {cnn_lstm_row['AQI_Category_Acc(%)']:.2f}%",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📈 1. Dự báo & Cảnh báo Trực quan",
            "🏆 2. So sánh 7 Mô hình (Baselines vs Đề xuất)",
            "🔬 3. Ablation Study & Đa tầm nhìn (Multi-Horizon)",
            "🧠 4. Giải thích Mô hình (Explainable AI)",
        ]
    )

    with tab1:
        st.subheader("Mô phỏng Dự báo Chuỗi thời gian trên Tập Kiểm thử (Test Set)")
        dates = pd.to_datetime(preds_npz["dates"])
        y_true = preds_npz["y_true"]
        n_test = len(dates)

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 2])
        with col_ctrl1:
            start_idx = st.slider("Chọn vị trí bắt đầu trên tập Test (giờ):", 0, max(0, n_test - 300), 1200, step=24)
        with col_ctrl2:
            window_len = st.selectbox("Độ dài cửa sổ hiển thị (giờ):", [72, 120, 168, 240, 360], index=2)
        with col_ctrl3:
            selected_models = st.multiselect(
                "Chọn các mô hình hiển thị:",
                ["CNN-BiLSTM-Attention", "CNN-LSTM", "LSTM", "GRU", "1D-CNN", "XGBoost", "Random Forest"],
                default=["CNN-BiLSTM-Attention", "CNN-LSTM", "LSTM"],
            )

        sl = slice(start_idx, min(n_test, start_idx + window_len))
        cur_aqi_pred = float(preds_npz["CNN-BiLSTM-Attention"][sl.stop - 1, 1])
        cur_pm_pred = float(preds_npz["CNN-BiLSTM-Attention"][sl.stop - 1, 0])
        cur_aqi_true = float(y_true[sl.stop - 1, 1])
        badge_label, badge_color = get_aqi_badge(cur_aqi_pred)

        st.markdown(
            f"""
            <div style="padding:14px 20px; border-radius:10px; background-color:{badge_color}22; border-left: 8px solid {badge_color}; margin-bottom:15px;">
                <h4 style="margin:0;">⏱️ Thời điểm dự báo: {dates[sl.stop - 1]} | Mức cảnh báo: <span style="color:{badge_color};">{badge_label}</span></h4>
                <p style="margin:4px 0 0 0; font-size:15px;">
                    <b>Dự báo (CNN-BiLSTM-Attention):</b> PM2.5 = <b>{cur_pm_pred:.1f} µg/m³</b> | AQI = <b>{cur_aqi_pred:.1f}</b>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <b>Thực tế đo đạc:</b> PM2.5 = <b>{y_true[sl.stop - 1, 0]:.1f} µg/m³</b> | AQI = <b>{cur_aqi_true:.1f}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chart_df_pm = pd.DataFrame({"Thời gian": dates[sl], "Thực tế (Ground Truth)": y_true[sl, 0]})
        chart_df_aqi = pd.DataFrame({"Thời gian": dates[sl], "Thực tế (Ground Truth)": y_true[sl, 1]})
        for m in selected_models:
            if m in preds_npz:
                chart_df_pm[m] = preds_npz[m][sl, 0]
                chart_df_aqi[m] = preds_npz[m][sl, 1]

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Diễn biến nồng độ bụi mịn PM2.5 (µg/m³)**")
            st.line_chart(chart_df_pm.set_index("Thời gian"))
        with c_right:
            st.markdown("**Diễn biến chỉ số chất lượng không khí AQI**")
            st.line_chart(chart_df_aqi.set_index("Thời gian"))

        st.image(os.path.join(FIG_DIR, "03_forecast_vs_actual_timeseries.png"), caption="Đồ thị dự báo 10 ngày cao điểm ô nhiễm với phân vùng màu AQI chuẩn US EPA")

    with tab2:
        st.subheader("Bảng Tổng hợp Kết quả Thực nghiệm 7 Mô hình trên Tập Kiểm thử")
        st.dataframe(
            df_comp.style.highlight_min(
                subset=["PM2.5_RMSE", "PM2.5_MAE", "AQI_RMSE", "AQI_MAE"],
                props="background-color: #1e8449; color: white; font-weight: bold;",
            ).highlight_max(
                subset=["PM2.5_R2", "AQI_R2", "AQI_Category_Acc(%)"],
                props="background-color: #1e8449; color: white; font-weight: bold;",
            ),
            use_container_width=True,
        )
        col_f1, col_f2 = st.columns([3, 2])
        with col_f1:
            st.image(os.path.join(FIG_DIR, "02_model_comparison_bars.png"), caption="So sánh RMSE và Độ chính xác phân loại mức cảnh báo AQI")
        with col_f2:
            st.image(os.path.join(FIG_DIR, "06_aqi_confusion_matrix.png"), caption="Ma trận nhầm lẫn 6 mức cảnh báo AQI của mô hình đề xuất")

    with tab3:
        st.subheader("Thực nghiệm Cắt bỏ thành phần (Ablation Study) & Dự báo Đa tầm nhìn")
        c_ab1, c_ab2 = st.columns(2)
        with c_ab1:
            st.markdown("#### 1. Vai trò của Khí tượng & Không gian Đa trạm")
            st.dataframe(df_ab_feat[["Feature_Set", "PM2.5_RMSE", "PM2.5_MAE", "AQI_RMSE", "AQI_Category_Acc(%)"]], use_container_width=True)
        with c_ab2:
            st.markdown("#### 2. Dự báo Đa tầm nhìn (t+1h, t+3h, t+6h, t+12h, t+24h)")
            st.dataframe(df_ab_hor[["Model", "Horizon_Label", "PM2.5_RMSE", "AQI_RMSE", "AQI_Category_Acc(%)"]], use_container_width=True)
        st.image(os.path.join(FIG_DIR, "04_ablation_studies.png"), caption="Đồ thị Ablation Study 1 & 2")

    with tab4:
        st.subheader("Giải thích Mô hình Học sâu (Explainable AI - XAI) & Phân tích Khám phá (EDA)")
        st.image(os.path.join(FIG_DIR, "05_xai_attention_and_importance.png"), caption="Độ quan trọng đặc trưng (Permutation Importance) và Phân bố trọng số Temporal Attention")
        st.image(os.path.join(FIG_DIR, "01_eda_correlation_heatmap.png"), caption="Ma trận tương quan Chất ô nhiễm - Khí tượng & Tính mùa vụ")
        st.dataframe(df_imp, use_container_width=True)


if __name__ == "__main__":
    main()
