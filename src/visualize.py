"""
Module trực quan hóa dữ liệu, kết quả thực nghiệm, Ablation Study và Giải thích mô hình (XAI)
cho báo cáo và slide bảo vệ đồ án Học máy nâng cao.
"""

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from src.aqi_calculator import aqi_to_level

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180


def plot_eda_overview(df: pd.DataFrame, out_dir: str):
    """Hình 1: Ma trận tương quan giữa Chất ô nhiễm - Khí tượng và Xu hướng AQI theo tháng."""
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "AQI", "TEMP", "PRES", "DEWP", "WSPM", "RAIN"]
    corr = df[cols].corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-0.8,
        vmax=1.0,
        ax=axes[0],
        annot_kws={"size": 8},
    )
    axes[0].set_title("A. Ma trận tương quan Chất ô nhiễm & Khí tượng", fontsize=12, fontweight="bold")

    monthly = df.groupby("month")[["PM2.5", "AQI"]].mean().reset_index()
    ax2 = axes[1]
    ax2.plot(monthly["month"], monthly["PM2.5"], marker="o", linewidth=2.5, color="#1f77b4", label="PM2.5 trung bình (µg/m³)")
    ax2.plot(monthly["month"], monthly["AQI"], marker="s", linewidth=2.5, color="#d62728", label="Chỉ số AQI trung bình")
    ax2.set_xticks(range(1, 13))
    ax2.set_xlabel("Tháng trong năm", fontsize=11)
    ax2.set_ylabel("Giá trị trung bình", fontsize=11)
    ax2.set_title("B. Biến thiên theo mùa của PM2.5 và AQI (2013 - 2017)", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "01_eda_correlation_heatmap.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_model_comparison(df_metrics: pd.DataFrame, out_dir: str):
    """Hình 2: Biểu đồ so sánh hiệu năng giữa các mô hình Baseline, CNN-LSTM và CNN-BiLSTM-Attention."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    models = df_metrics["Model"].tolist()
    colors = ["#95a5a6" if "CNN-LSTM" not in m and "Attention" not in m else ("#2980b9" if m == "CNN-LSTM" else "#e74c3c") for m in models]

    # Panel 1: PM2.5 RMSE
    bars1 = axes[0].bar(models, df_metrics["PM2.5_RMSE"], color=colors, edgecolor="black", alpha=0.9)
    axes[0].set_title("A. Sai số RMSE dự báo PM2.5 (µg/m³) ↓", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("RMSE (Thấp hơn là tốt hơn)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars1:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}", ha="center", fontsize=9, fontweight="bold")

    # Panel 2: AQI RMSE
    bars2 = axes[1].bar(models, df_metrics["AQI_RMSE"], color=colors, edgecolor="black", alpha=0.9)
    axes[1].set_title("B. Sai số RMSE dự báo chỉ số AQI ↓", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("RMSE (Thấp hơn là tốt hơn)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars2:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.2f}", ha="center", fontsize=9, fontweight="bold")

    # Panel 3: Độ chính xác phân loại mức cảnh báo AQI
    bars3 = axes[2].bar(models, df_metrics["AQI_Category_Acc(%)"], color=colors, edgecolor="black", alpha=0.9)
    axes[2].set_title("C. Độ chính xác phân loại mức cảnh báo AQI (%) ↑", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Accuracy % (Cao hơn là tốt hơn)")
    axes[2].set_ylim(50, 100)
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars3:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}%", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(out_dir, "02_model_comparison_bars.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_forecast_timeseries(
    dates: np.ndarray,
    y_true: np.ndarray,
    preds_dict: Dict[str, np.ndarray],
    out_dir: str,
    window_hours: int = 240,
):
    """Hình 3: So sánh chuỗi thời gian Thực tế vs Dự báo trong đợt ô nhiễm cao điểm (240 giờ)."""
    # Chọn đoạn 240 giờ có đỉnh ô nhiễm rõ nét trong tập Test
    pm_true = y_true[:, 0]
    best_start = int(np.argmax(np.convolve(pm_true, np.ones(window_hours) / window_hours, mode="valid")))
    sl = slice(best_start, best_start + window_hours)

    t_axis = pd.to_datetime(dates[sl])
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)

    # Subplot 1: PM2.5
    axes[0].plot(t_axis, y_true[sl, 0], color="black", linewidth=2.0, label="Thực tế (Ground Truth)")
    if "LSTM" in preds_dict:
        axes[0].plot(t_axis, preds_dict["LSTM"][sl, 0], color="#f39c12", linestyle="--", linewidth=1.4, label="LSTM thuần")
    if "CNN-LSTM" in preds_dict:
        axes[0].plot(t_axis, preds_dict["CNN-LSTM"][sl, 0], color="#2980b9", linestyle="-.", linewidth=1.6, label="CNN-LSTM")
    if "CNN-BiLSTM-Attention" in preds_dict:
        axes[0].plot(
            t_axis,
            preds_dict["CNN-BiLSTM-Attention"][sl, 0],
            color="#e74c3c",
            linewidth=1.8,
            label="CNN-BiLSTM-Attention (Đề xuất)",
        )
    axes[0].set_ylabel("Nồng độ PM2.5 (µg/m³)", fontsize=11, fontweight="bold")
    axes[0].set_title("A. Dự báo nồng độ bụi mịn PM2.5 trên tập kiểm thử (10 ngày cao điểm)", fontsize=12, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper right")

    # Subplot 2: AQI với vùng màu cảnh báo
    axes[1].axhspan(0, 50, color="#00E400", alpha=0.12, label="Tốt (0-50)")
    axes[1].axhspan(50, 100, color="#FFFF00", alpha=0.12, label="Trung bình (51-100)")
    axes[1].axhspan(100, 150, color="#FF7E00", alpha=0.12, label="Kém (101-150)")
    axes[1].axhspan(150, 200, color="#FF0000", alpha=0.12, label="Xấu (151-200)")
    axes[1].axhspan(200, 300, color="#8F3F97", alpha=0.12, label="Rất xấu (201-300)")
    axes[1].axhspan(300, 500, color="#7E0023", alpha=0.12, label="Nguy hại (>300)")

    axes[1].plot(t_axis, y_true[sl, 1], color="black", linewidth=2.0, label="Thực tế (Ground Truth)")
    if "CNN-LSTM" in preds_dict:
        axes[1].plot(t_axis, preds_dict["CNN-LSTM"][sl, 1], color="#2980b9", linestyle="-.", linewidth=1.6, label="CNN-LSTM")
    if "CNN-BiLSTM-Attention" in preds_dict:
        axes[1].plot(
            t_axis,
            preds_dict["CNN-BiLSTM-Attention"][sl, 1],
            color="#e74c3c",
            linewidth=1.8,
            label="CNN-BiLSTM-Attention (Đề xuất)",
        )
    axes[1].set_ylabel("Chỉ số AQI", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Thời gian", fontsize=11)
    axes[1].set_ylim(0, min(500, float(np.max(y_true[sl, 1]) * 1.15)))
    axes[1].set_title("B. Dự báo chỉ số AQI và phân vùng ngưỡng cảnh báo sức khỏe", fontsize=12, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper right", ncol=3, fontsize=8.5)

    plt.tight_layout()
    path = os.path.join(out_dir, "03_forecast_vs_actual_timeseries.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_ablation_studies(
    df_feat_ablation: pd.DataFrame,
    df_horizon_ablation: pd.DataFrame,
    out_dir: str,
):
    """Hình 4: Kết quả Ablation Study (Nhóm đặc trưng & Đa tầm nhìn dự báo Multi-Horizon)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel A: Feature Group Ablation
    x = np.arange(len(df_feat_ablation))
    width = 0.35
    b1 = axes[0].bar(x - width / 2, df_feat_ablation["PM2.5_RMSE"], width, label="PM2.5 RMSE (µg/m³)", color="#3498db", edgecolor="black")
    b2 = axes[0].bar(x + width / 2, df_feat_ablation["AQI_RMSE"], width, label="AQI RMSE", color="#e67e22", edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_feat_ablation["Feature_Set"], rotation=12)
    axes[0].set_ylabel("Sai số RMSE (Thấp hơn là tốt hơn)")
    axes[0].set_title("A. Ablation Study 1: Đóng góp của Khí tượng & Không gian đa trạm", fontsize=11, fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"{b.get_height():.2f}", ha="center", fontsize=8.5, fontweight="bold")

    # Panel B: Multi-Horizon Forecasting
    for model_name, style, color in [
        ("LSTM", "--o", "#7f8c8d"),
        ("CNN-LSTM", "-.s", "#2980b9"),
        ("CNN-BiLSTM-Attention", "-^", "#e74c3c"),
    ]:
        sub = df_horizon_ablation[df_horizon_ablation["Model"] == model_name]
        if not sub.empty:
            axes[1].plot(
                sub["Horizon_Label"],
                sub["PM2.5_RMSE"],
                style,
                color=color,
                linewidth=2.2,
                markersize=7,
                label=model_name,
            )
    axes[1].set_xlabel("Tầm nhìn dự báo tương lai (Forecasting Horizon)")
    axes[1].set_ylabel("PM2.5 RMSE (µg/m³)")
    axes[1].set_title("B. Ablation Study 2: Dự báo đa tầm nhìn (t+1h đến t+24h)", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "04_ablation_studies.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_xai_analysis(
    df_importance: pd.DataFrame,
    attn_weights: np.ndarray,
    out_dir: str,
):
    """Hình 5: Giải thích mô hình (XAI) - Độ quan trọng đặc trưng & Trọng số Temporal Attention."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Panel A: Top 12 Permutation Feature Importance
    top_df = df_importance.head(12).iloc[::-1]
    axes[0].barh(top_df["Feature"], top_df["PM2.5_Delta_RMSE"], color="#2ecc71", edgecolor="black", alpha=0.88)
    axes[0].set_xlabel("Mức tăng RMSE khi hoán vị biến (ΔRMSE µg/m³)")
    axes[0].set_title("A. Giải thích mô hình: Top 12 biến ảnh hưởng mạnh nhất (XAI)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    # Panel B: Temporal Attention Weights across Lookback Window
    mean_attn = np.mean(attn_weights, axis=0)
    std_attn = np.std(attn_weights, axis=0)
    lookback = len(mean_attn)
    lags = [f"t-{lookback - 1 - i}" if i < lookback - 1 else "t" for i in range(lookback)]

    axes[1].plot(range(lookback), mean_attn, marker="o", color="#8e44ad", linewidth=2.2, label="Trọng số Attention trung bình")
    axes[1].fill_between(
        range(lookback),
        np.maximum(0, mean_attn - std_attn),
        mean_attn + std_attn,
        color="#8e44ad",
        alpha=0.18,
        label="Độ lệch chuẩn (±1 SD)",
    )
    axes[1].set_xticks(range(0, lookback, 2))
    axes[1].set_xticklabels([lags[i] for i in range(0, lookback, 2)], rotation=30)
    axes[1].set_xlabel("Bước thời gian trong cửa sổ quá khứ (Lookback Window 24h)")
    axes[1].set_ylabel("Trọng số Attention (α_t)")
    axes[1].set_title("B. Phân bố trọng số Temporal Attention theo độ trễ thời gian", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(out_dir, "05_xai_attention_and_importance.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_aqi_confusion_matrix(y_true_aqi: np.ndarray, y_pred_aqi: np.ndarray, out_dir: str):
    """Hình 6: Ma trận nhầm lẫn (Confusion Matrix) cho 6 mức độ cảnh báo AQI."""
    true_lvl = aqi_to_level(y_true_aqi)
    pred_lvl = aqi_to_level(y_pred_aqi)
    labels = ["Tốt\n(0-50)", "Trung bình\n(51-100)", "Kém\n(101-150)", "Xấu\n(151-200)", "Rất xấu\n(201-300)", "Nguy hại\n(>300)"]
    cm = confusion_matrix(true_lvl, pred_lvl, labels=[0, 1, 2, 3, 4, 5])
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cbar_kws={"label": "Tỷ lệ dự báo đúng theo hàng (%)"},
    )
    ax.set_xlabel("Mức cảnh báo AQI Dự báo", fontsize=11, fontweight="bold")
    ax.set_ylabel("Mức cảnh báo AQI Thực tế", fontsize=11, fontweight="bold")
    ax.set_title("Ma trận nhầm lẫn phân loại 6 ngưỡng cảnh báo AQI (%)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(out_dir, "06_aqi_confusion_matrix.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
