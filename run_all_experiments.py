"""
Script thực thi toàn bộ quy trình thực nghiệm cho đồ án Học máy nâng cao:
- Tiền xử lý & tạo bộ dữ liệu Spatio-Temporal (35,064 giờ x 22 đặc trưng)
- Huấn luyện 7 mô hình (Random Forest, XGBoost, 1D-CNN, LSTM, GRU, CNN-LSTM, CNN-BiLSTM-Attention)
- Chạy 2 kịch bản Ablation Study (Nhóm đặc trưng & Đa tầm nhìn dự báo t+1h -> t+24h)
- Phân tích Explainable AI (Permutation Importance & Temporal Attention Weights)
- Xuất đầy đủ bảng số liệu CSV/JSON và 6 biểu đồ chất lượng cao cho báo cáo.
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch

from src.models import (
    CNN1DModel,
    CNNBiLSTMAttentionModel,
    CNNLSTMModel,
    GRUModel,
    LSTMModel,
)
from src.preprocessing import load_and_prepare_dataset, prepare_splits
from src.train_eval import (
    compute_metrics,
    compute_permutation_importance,
    set_seed,
    train_ml_baseline,
    train_pytorch_model,
)
from src.visualize import (
    plot_ablation_studies,
    plot_aqi_confusion_matrix,
    plot_eda_overview,
    plot_forecast_timeseries,
    plot_model_comparison,
    plot_xai_analysis,
)


def main():
    start_all = time.time()
    set_seed(42)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_dir = os.path.join(base_dir, "data", "raw")
    proc_dir = os.path.join(base_dir, "data", "processed")
    model_dir = os.path.join(base_dir, "models")
    res_dir = os.path.join(base_dir, "results")
    fig_dir = os.path.join(res_dir, "figures")

    for d in [proc_dir, model_dir, res_dir, fig_dir]:
        os.makedirs(d, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/6] Đang chạy trên thiết bị: {device.upper()} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    # 1. Load & Prepare Full Spatio-Temporal Dataset
    print("[2/6] Đang tiền xử lý dữ liệu và tính chỉ số AQI chuẩn US EPA...")
    df_full, feature_cols_full = load_and_prepare_dataset(
        raw_dir=raw_dir,
        target_station="Aotizhongxin",
        neighbor_stations=["Dongsi", "Guanyuan"],
        include_meteo=True,
        include_neighbors=True,
    )
    df_full.to_csv(os.path.join(proc_dir, "beijing_aotizhongxin_processed.csv"), index=False)
    print(f"      -> Hoàn tất! Kích thước: {df_full.shape[0]} dòng x {len(feature_cols_full)} đặc trưng đầu vào.")

    # Vẽ biểu đồ EDA
    plot_eda_overview(df_full, fig_dir)

    splits_full = prepare_splits(
        df=df_full,
        feature_cols=feature_cols_full,
        target_cols=["PM2.5", "AQI"],
        lookback=24,
        horizon=1,
    )
    y_true_test = splits_full["scaler_y"].inverse_transform(splits_full["y_test"])
    input_dim = len(feature_cols_full)

    # 2. Huấn luyện các mô hình Baseline & Mô hình Đề xuất (t+1h)
    print("[3/6] Đang huấn luyện 7 mô hình (Machine Learning & Deep Learning)...")
    comparison_rows = []
    preds_dict = {}
    histories = {}

    # 2.1 Random Forest & XGBoost
    for ml_name in ["Random Forest", "XGBoost"]:
        t0 = time.time()
        preds = train_ml_baseline(splits_full, model_type=ml_name)
        m = compute_metrics(y_true_test, preds)
        m["Model"] = ml_name
        m["Train_Time(s)"] = round(time.time() - t0, 1)
        comparison_rows.append(m)
        preds_dict[ml_name] = preds
        print(f"      - {ml_name:22s} | PM2.5 RMSE: {m['PM2.5_RMSE']:6.2f} | AQI RMSE: {m['AQI_RMSE']:6.2f} | AQI Acc: {m['AQI_Category_Acc(%)']:5.2f}%")

    # 2.2 Các mô hình Học sâu
    dl_configs = [
        ("1D-CNN", CNN1DModel(input_dim=input_dim, output_dim=2, hidden_dim=64)),
        ("LSTM", LSTMModel(input_dim=input_dim, output_dim=2, hidden_dim=64, num_layers=2)),
        ("GRU", GRUModel(input_dim=input_dim, output_dim=2, hidden_dim=64, num_layers=2)),
        ("CNN-LSTM", CNNLSTMModel(input_dim=input_dim, output_dim=2, cnn_channels=64, lstm_hidden=64, num_layers=2)),
        (
            "CNN-BiLSTM-Attention",
            CNNBiLSTMAttentionModel(input_dim=input_dim, output_dim=2, cnn_channels=64, lstm_hidden=64, num_layers=2),
        ),
    ]

    trained_models = {}
    for name, net in dl_configs:
        set_seed(42)
        t0 = time.time()
        model_trained, hist, preds = train_pytorch_model(
            model=net,
            splits=splits_full,
            epochs=25,
            batch_size=256,
            lr=1e-3,
            device=device,
        )
        m = compute_metrics(y_true_test, preds)
        m["Model"] = name
        m["Train_Time(s)"] = round(time.time() - t0, 1)
        comparison_rows.append(m)
        preds_dict[name] = preds
        histories[name] = hist
        trained_models[name] = model_trained
        torch.save(model_trained.state_dict(), os.path.join(model_dir, f"{name.lower().replace('-', '_')}.pt"))
        print(f"      - {name:22s} | PM2.5 RMSE: {m['PM2.5_RMSE']:6.2f} | AQI RMSE: {m['AQI_RMSE']:6.2f} | AQI Acc: {m['AQI_Category_Acc(%)']:5.2f}%")

    df_comp = pd.DataFrame(comparison_rows)
    cols_order = [
        "Model",
        "PM2.5_RMSE",
        "PM2.5_MAE",
        "PM2.5_MAPE(%)",
        "PM2.5_R2",
        "PM2.5_Peak_RMSE",
        "AQI_RMSE",
        "AQI_MAE",
        "AQI_MAPE(%)",
        "AQI_R2",
        "AQI_Peak_RMSE",
        "AQI_Category_Acc(%)",
        "AQI_Category_F1(%)",
        "Train_Time(s)",
    ]
    df_comp = df_comp[cols_order]
    df_comp.to_csv(os.path.join(res_dir, "model_comparison.csv"), index=False)

    # Lưu dự báo tập Test để phục vụ Web Demo Streamlit
    np.savez_compressed(
        os.path.join(res_dir, "test_predictions.npz"),
        dates=splits_full["test_dates"].astype(str),
        y_true=y_true_test,
        **{k: v for k, v in preds_dict.items()},
    )

    # 3. Ablation Study 1: Đóng góp của nhóm đặc trưng (Chất ô nhiễm vs +Khí tượng vs +Đa trạm)
    print("[4/6] Đang chạy Ablation Study 1 (Đánh giá vai trò của biến Khí tượng & Không gian đa trạm)...")
    feat_ablation_rows = []
    ablation_configs = [
        ("1. Chỉ Chất ô nhiễm (7 biến)", False, False),
        ("2. + Khí tượng & Thời gian (18 biến)", True, False),
        ("3. + Không gian đa trạm (22 biến)", True, True),
    ]
    for label, inc_meteo, inc_nb in ablation_configs:
        if inc_meteo and inc_nb:
            # Kế thừa kết quả đã chạy của CNN-BiLSTM-Attention (Full 22 biến)
            full_row = df_comp[df_comp["Model"] == "CNN-BiLSTM-Attention"].iloc[0].to_dict()
            full_row["Feature_Set"] = label
            feat_ablation_rows.append(full_row)
            continue

        df_sub, fcols_sub = load_and_prepare_dataset(
            raw_dir=raw_dir,
            target_station="Aotizhongxin",
            neighbor_stations=["Dongsi", "Guanyuan"],
            include_meteo=inc_meteo,
            include_neighbors=inc_nb,
        )
        sp_sub = prepare_splits(df_sub, fcols_sub, lookback=24, horizon=1)
        set_seed(42)
        net_sub = CNNBiLSTMAttentionModel(input_dim=len(fcols_sub), output_dim=2, cnn_channels=64, lstm_hidden=64, num_layers=2)
        _, _, preds_sub = train_pytorch_model(net_sub, sp_sub, epochs=22, batch_size=256, lr=1e-3, device=device)
        yt_sub = sp_sub["scaler_y"].inverse_transform(sp_sub["y_test"])
        m_sub = compute_metrics(yt_sub, preds_sub)
        m_sub["Feature_Set"] = label
        feat_ablation_rows.append(m_sub)
        print(f"      - {label:36s} | PM2.5 RMSE: {m_sub['PM2.5_RMSE']:6.2f} | AQI RMSE: {m_sub['AQI_RMSE']:6.2f}")

    df_feat_ablation = pd.DataFrame(feat_ablation_rows)
    df_feat_ablation.to_csv(os.path.join(res_dir, "ablation_features.csv"), index=False)

    # 4. Ablation Study 2: Dự báo đa tầm nhìn (Multi-Horizon Forecasting: t+1h, t+3h, t+6h, t+12h, t+24h)
    print("[5/6] Đang chạy Ablation Study 2 (Dự báo đa tầm nhìn t+1h, t+3h, t+6h, t+12h, t+24h)...")
    horizon_rows = []
    horizons = [1, 3, 6, 12, 24]
    for h in horizons:
        sp_h = prepare_splits(df_full, feature_cols_full, lookback=24, horizon=h)
        yt_h = sp_h["scaler_y"].inverse_transform(sp_h["y_test"])
        for m_name, cls in [
            ("LSTM", lambda: LSTMModel(input_dim=input_dim, output_dim=2, hidden_dim=64, num_layers=2)),
            ("CNN-LSTM", lambda: CNNLSTMModel(input_dim=input_dim, output_dim=2, cnn_channels=64, lstm_hidden=64, num_layers=2)),
            (
                "CNN-BiLSTM-Attention",
                lambda: CNNBiLSTMAttentionModel(input_dim=input_dim, output_dim=2, cnn_channels=64, lstm_hidden=64, num_layers=2),
            ),
        ]:
            if h == 1:
                m_row = df_comp[df_comp["Model"] == m_name].iloc[0].to_dict()
            else:
                set_seed(42)
                _, _, p_h = train_pytorch_model(cls(), sp_h, epochs=18, batch_size=256, lr=1e-3, device=device)
                m_row = compute_metrics(yt_h, p_h)
                m_row["Model"] = m_name
            m_row["Horizon"] = h
            m_row["Horizon_Label"] = f"t+{h}h"
            horizon_rows.append(m_row)
        print(f"      - Hoàn tất tầm nhìn dự báo t+{h}h")

    df_horizon_ablation = pd.DataFrame(horizon_rows)
    df_horizon_ablation.to_csv(os.path.join(res_dir, "ablation_horizons.csv"), index=False)

    # 5. Explainable AI (XAI) & Xuất toàn bộ biểu đồ
    print("[6/6] Đang phân tích Explainable AI (Attention Weights & Feature Importance) và vẽ biểu đồ...")
    best_model = trained_models["CNN-BiLSTM-Attention"]
    best_model.eval()
    with torch.no_grad():
        x_test_tensor = torch.from_numpy(splits_full["X_test"]).to(device)
        _, attn_weights = best_model(x_test_tensor, return_attention=True)
        attn_weights_np = attn_weights.cpu().numpy()

    df_importance = compute_permutation_importance(best_model, splits_full, device=device)
    df_importance.to_csv(os.path.join(res_dir, "feature_importance.csv"), index=False)
    np.save(os.path.join(res_dir, "attention_weights.npy"), attn_weights_np)

    plot_model_comparison(df_comp, fig_dir)
    plot_forecast_timeseries(splits_full["test_dates"], y_true_test, preds_dict, fig_dir)
    plot_ablation_studies(df_feat_ablation, df_horizon_ablation, fig_dir)
    plot_xai_analysis(df_importance, attn_weights_np, fig_dir)
    plot_aqi_confusion_matrix(y_true_test[:, 1], preds_dict["CNN-BiLSTM-Attention"][:, 1], fig_dir)

    summary = {
        "dataset": "UCI Beijing Multi-Site Air-Quality Dataset (2013-2017)",
        "target_station": "Aotizhongxin (Central Beijing)",
        "neighbor_stations": ["Dongsi", "Guanyuan"],
        "total_hours": int(len(df_full)),
        "num_features": int(input_dim),
        "feature_names": feature_cols_full,
        "total_runtime_sec": round(time.time() - start_all, 1),
        "best_model_metrics": df_comp[df_comp["Model"] == "CNN-BiLSTM-Attention"].iloc[0].to_dict(),
        "cnn_lstm_metrics": df_comp[df_comp["Model"] == "CNN-LSTM"].iloc[0].to_dict(),
        "histories": histories,
    }
    with open(os.path.join(res_dir, "summary_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== HOÀN TẤT TOÀN BỘ THỰC NGHIỆM TRONG {summary['total_runtime_sec']} GIÂY! ===")


if __name__ == "__main__":
    main()
