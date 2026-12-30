"""
Giao diện Web Demo bằng Streamlit cho đề tài:
Dự báo chỉ số chất lượng không khí (AQI) và bụi mịn PM2.5 bằng mô hình CNN-LSTM.
Chạy ứng dụng: streamlit run app.py
"""

import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from src.aqi_calculator import AQI_CATEGORIES

st.set_page_config(
    page_title="Dự báo AQI và PM2.5 - CNN-LSTM",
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
    df_comp = pd.read_csv(os.path.join(RES_DIR, "model_comparison.csv"))
    df_ab_feat = pd.read_csv(os.path.join(RES_DIR, "ablation_features.csv"))
    df_ab_hor = pd.read_csv(os.path.join(RES_DIR, "ablation_horizons.csv"))
    df_imp = pd.read_csv(os.path.join(RES_DIR, "feature_importance.csv"))
    preds_npz = dict(np.load(os.path.join(RES_DIR, "test_predictions.npz"), allow_pickle=True))
    with open(os.path.join(RES_DIR, "summary_report.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    return df_comp, df_ab_feat, df_ab_hor, df_imp, preds_npz, summary


def main():
    st.title("Dự báo chỉ số AQI và bụi mịn PM2.5 bằng mô hình CNN-LSTM")
    st.caption("Học phần: Học máy nâng cao | Bộ dữ liệu: UCI Beijing (trạm Aotizhongxin, 2013 - 2017)")

    if not os.path.exists(os.path.join(RES_DIR, "model_comparison.csv")):
        st.warning("Chưa có kết quả huấn luyện. Vui lòng chạy `python run_all_experiments.py` trước.")
        return

    df_comp, df_ab_feat, df_ab_hor, df_imp, preds_npz, summary = load_results()

    best_row = df_comp[df_comp["Model"] == "CNN-BiLSTM-Attention"].iloc[0]
    cnn_lstm_row = df_comp[df_comp["Model"] == "CNN-LSTM"].iloc[0]

    # 4 chỉ số tổng quan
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
        "Độ chính xác phân mức AQI (6 mức)",
        f"{best_row['AQI_Category_Acc(%)']:.2f}%",
        f"F1 = {best_row['AQI_Category_F1(%)']:.2f}%",
    )
    c4.metric(
        "PM2.5 RMSE (CNN-LSTM)",
        f"{cnn_lstm_row['PM2.5_RMSE']:.2f} µg/m³",
        f"AQI Acc = {cnn_lstm_row['AQI_Category_Acc(%)']:.2f}%",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Dự báo trực quan",
            "2. So sánh các mô hình",
            "3. Thử nghiệm đặc trưng & tầm dự báo",
            "4. Phân tích mức độ ảnh hưởng",
        ]
    )

    with tab1:
        st.subheader("Kiểm thử dự báo trên tập Test")
        dates = pd.to_datetime(preds_npz["dates"])
        y_true = preds_npz["y_true"]
        n_test = len(dates)

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 2])
        with col_ctrl1:
            start_idx = st.slider("Chọn vị trí bắt đầu trên tập Test (giờ):", 0, max(0, n_test - 300), 1200, step=24)
        with col_ctrl2:
            window_len = st.selectbox("Số giờ hiển thị:", [72, 120, 168, 240, 360], index=2)
        with col_ctrl3:
            selected_models = st.multiselect(
                "Chọn mô hình hiển thị:",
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
            <div style="padding:14px 20px; border-radius:8px; background-color:{badge_color}22; border-left: 6px solid {badge_color}; margin-bottom:15px;">
                <h4 style="margin:0;">Thời điểm dự báo: {dates[sl.stop - 1]} | Mức cảnh báo: <span style="color:{badge_color};">{badge_label}</span></h4>
                <p style="margin:4px 0 0 0; font-size:15px;">
                    <b>Dự báo (CNN-BiLSTM-Attention):</b> PM2.5 = <b>{cur_pm_pred:.1f} µg/m³</b> | AQI = <b>{cur_aqi_pred:.1f}</b>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <b>Thực tế:</b> PM2.5 = <b>{y_true[sl.stop - 1, 0]:.1f} µg/m³</b> | AQI = <b>{cur_aqi_true:.1f}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        chart_df_pm = pd.DataFrame({"Thời gian": dates[sl], "Thực tế": y_true[sl, 0]})
        chart_df_aqi = pd.DataFrame({"Thời gian": dates[sl], "Thực tế": y_true[sl, 1]})
        for m in selected_models:
            if m in preds_npz:
                chart_df_pm[m] = preds_npz[m][sl, 0]
                chart_df_aqi[m] = preds_npz[m][sl, 1]

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Biểu đồ nồng độ PM2.5 (µg/m³)**")
            st.line_chart(chart_df_pm.set_index("Thời gian"))
        with c_right:
            st.markdown("**Biểu đồ chỉ số AQI**")
            st.line_chart(chart_df_aqi.set_index("Thời gian"))

        st.image(os.path.join(FIG_DIR, "03_forecast_vs_actual_timeseries.png"), caption="So sánh kết quả dự báo và thực tế trong 10 ngày ô nhiễm cao điểm")

    with tab2:
        st.subheader("Bảng kết quả đánh giá các mô hình trên tập Test")
        st.dataframe(
            df_comp.style.highlight_min(
                subset=["PM2.5_RMSE", "PM2.5_MAE", "AQI_RMSE", "AQI_MAE"],
                props="background-color: #1e8449; color: white; font-weight: bold;",
            ).highlight_max(
                subset=["PM2.5_R2", "AQI_R2", "AQI_Category_Acc(%)"],
                props="background-color: #1e8449; color: white; font-weight: bold;",
            ),
            width="stretch",
        )
        col_f1, col_f2 = st.columns([3, 2])
        with col_f1:
            st.image(os.path.join(FIG_DIR, "02_model_comparison_bars.png"), caption="So sánh RMSE và độ chính xác phân loại mức AQI giữa các mô hình")
        with col_f2:
            st.image(os.path.join(FIG_DIR, "06_aqi_confusion_matrix.png"), caption="Ma trận nhầm lẫn phân loại 6 mức AQI")

    with tab3:
        st.subheader("Kết quả thử nghiệm bộ đặc trưng và các mốc thời gian dự báo")
        c_ab1, c_ab2 = st.columns(2)
        with c_ab1:
            st.markdown("#### 1. Thử nghiệm các nhóm đặc trưng đầu vào")
            st.dataframe(df_ab_feat[["Feature_Set", "PM2.5_RMSE", "PM2.5_MAE", "AQI_RMSE", "AQI_Category_Acc(%)"]], width="stretch")
        with c_ab2:
            st.markdown("#### 2. Dự báo theo nhiều mốc thời gian (t+1h đến t+24h)")
            st.dataframe(df_ab_hor[["Model", "Horizon_Label", "PM2.5_RMSE", "AQI_RMSE", "AQI_Category_Acc(%)"]], width="stretch")
        st.image(os.path.join(FIG_DIR, "04_ablation_studies.png"), caption="Biểu đồ thử nghiệm nhóm đặc trưng và tầm dự báo")

    with tab4:
        st.subheader("Phân tích mức độ ảnh hưởng của biến đầu vào và tương quan dữ liệu")
        st.image(os.path.join(FIG_DIR, "05_xai_attention_and_importance.png"), caption="Mức độ ảnh hưởng của các biến (Permutation Importance) và trọng số Attention")
        st.image(os.path.join(FIG_DIR, "01_eda_correlation_heatmap.png"), caption="Ma trận tương quan giữa các chất ô nhiễm và biến khí tượng")
        st.dataframe(df_imp, width="stretch")


if __name__ == "__main__":
    main()
