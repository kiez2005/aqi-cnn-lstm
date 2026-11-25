"""
Pipeline Huấn luyện, Đánh giá, Ablation Study & Giải thích mô hình (XAI)
cho đề tài: Dự báo AQI và Bụi mịn PM2.5 bằng mô hình Học sâu CNN-LSTM.
"""

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from torch.utils.data import DataLoader, TensorDataset

from src.aqi_calculator import aqi_to_level
from src.models import (
    CNN1DModel,
    CNNBiLSTMAttentionModel,
    CNNLSTMModel,
    GRUModel,
    LSTMModel,
)
from src.preprocessing import load_and_prepare_dataset, prepare_splits


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Tính đầy đủ bộ chỉ số đánh giá hồi quy & phân loại mức cảnh báo AQI."""
    y_true = np.maximum(y_true, 0.0)
    y_pred = np.maximum(y_pred, 0.0)

    metrics = {}
    targets = ["PM2.5", "AQI"]
    for idx, name in enumerate(targets):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        rmse = float(np.sqrt(mean_squared_error(yt, yp)))
        mae = float(mean_absolute_error(yt, yp))
        # sMAPE / MAPE có ngưỡng tránh chia cho giá trị quá nhỏ
        valid_mask = yt >= 10.0
        mape = float(np.mean(np.abs((yt[valid_mask] - yp[valid_mask]) / yt[valid_mask])) * 100.0)
        r2 = float(r2_score(yt, yp))

        # Sai số riêng cho các đợt ô nhiễm cao (Peak Events: PM2.5 >= 75 hoặc AQI >= 150)
        peak_thresh = 75.0 if name == "PM2.5" else 150.0
        peak_mask = yt >= peak_thresh
        peak_rmse = float(np.sqrt(mean_squared_error(yt[peak_mask], yp[peak_mask]))) if np.any(peak_mask) else 0.0

        metrics[f"{name}_RMSE"] = round(rmse, 3)
        metrics[f"{name}_MAE"] = round(mae, 3)
        metrics[f"{name}_MAPE(%)"] = round(mape, 2)
        metrics[f"{name}_R2"] = round(r2, 4)
        metrics[f"{name}_Peak_RMSE"] = round(peak_rmse, 3)

    # Đánh giá độ chính xác phân loại 6 mức cảnh báo AQI (0..5)
    true_levels = aqi_to_level(y_true[:, 1])
    pred_levels = aqi_to_level(y_pred[:, 1])
    metrics["AQI_Category_Acc(%)"] = round(float(accuracy_score(true_levels, pred_levels) * 100.0), 2)
    metrics["AQI_Category_F1(%)"] = round(float(f1_score(true_levels, pred_levels, average="weighted") * 100.0), 2)
    return metrics


def train_pytorch_model(
    model: nn.Module,
    splits: Dict,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "cuda",
) -> Tuple[nn.Module, Dict[str, List[float]], np.ndarray]:
    """Huấn luyện mô hình PyTorch với HuberLoss + AdamW + CosineAnnealingLR + Early Stopping."""
    model = model.to(device)
    train_ds = TensorDataset(torch.from_numpy(splits["X_train"]), torch.from_numpy(splits["y_train"]))
    val_ds = TensorDataset(torch.from_numpy(splits["X_val"]), torch.from_numpy(splits["y_val"]))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(bx)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                loss = criterion(out, by)
                val_loss += loss.item() * len(bx)
        val_loss /= len(val_ds)
        scheduler.step()

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Dự báo trên tập Test
    model.eval()
    test_ds = TensorDataset(torch.from_numpy(splits["X_test"]))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    preds_norm = []
    with torch.no_grad():
        for (bx,) in test_loader:
            bx = bx.to(device)
            preds_norm.append(model(bx).cpu().numpy())
    preds_norm = np.vstack(preds_norm)
    preds_real = splits["scaler_y"].inverse_transform(preds_norm)
    return model, history, np.maximum(preds_real, 0.0)


def train_ml_baseline(splits: Dict, model_type: str = "XGBoost") -> np.ndarray:
    """Huấn luyện mô hình Machine Learning truyền thống (XGBoost / Random Forest) trên đặc trưng phẳng + thống kê cửa sổ."""
    X_tr, X_te = splits["X_train"], splits["X_test"]
    # Lấy bước thời gian cuối cùng (t) + trung bình 24h + độ lệch chuẩn 24h + bước (t-1), (t-2)
    def extract_tabular_features(X_seq: np.ndarray) -> np.ndarray:
        last_1 = X_seq[:, -1, :]
        last_2 = X_seq[:, -2, :]
        last_3 = X_seq[:, -3, :]
        mean_all = np.mean(X_seq, axis=1)
        std_all = np.std(X_seq, axis=1)
        return np.hstack([last_1, last_2, last_3, mean_all, std_all])

    X_train_tab = extract_tabular_features(X_tr)
    X_test_tab = extract_tabular_features(X_te)
    y_train = splits["y_train"]

    preds_norm = np.zeros_like(splits["y_test"])
    if model_type == "XGBoost":
        from xgboost import XGBRegressor

        for target_idx in range(y_train.shape[1]):
            reg = XGBRegressor(
                n_estimators=250,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
            )
            reg.fit(X_train_tab, y_train[:, target_idx])
            preds_norm[:, target_idx] = reg.predict(X_test_tab)
    else:
        reg = RandomForestRegressor(n_estimators=120, max_depth=14, random_state=42, n_jobs=-1)
        reg.fit(X_train_tab, y_train)
        preds_norm = reg.predict(X_test_tab)

    preds_real = splits["scaler_y"].inverse_transform(preds_norm)
    return np.maximum(preds_real, 0.0)


def compute_permutation_importance(
    model: nn.Module,
    splits: Dict,
    device: str = "cuda",
) -> pd.DataFrame:
    """Tính độ quan trọng của từng biến đầu vào (Permutation Feature Importance) đối với mô hình học sâu."""
    model.eval()
    X_test = splits["X_test"]
    y_true = splits["scaler_y"].inverse_transform(splits["y_test"])

    with torch.no_grad():
        base_pred_norm = model(torch.from_numpy(X_test).to(device)).cpu().numpy()
    base_pred = splits["scaler_y"].inverse_transform(base_pred_norm)
    base_rmse_pm = np.sqrt(mean_squared_error(y_true[:, 0], base_pred[:, 0]))
    base_rmse_aqi = np.sqrt(mean_squared_error(y_true[:, 1], base_pred[:, 1]))

    importances = []
    rng = np.random.default_rng(42)
    for col_idx, col_name in enumerate(splits["feature_cols"]):
        X_perm = X_test.copy()
        perm_order = rng.permutation(len(X_perm))
        X_perm[:, :, col_idx] = X_perm[perm_order, :, col_idx]
        with torch.no_grad():
            p_norm = model(torch.from_numpy(X_perm).to(device)).cpu().numpy()
        p_real = splits["scaler_y"].inverse_transform(p_norm)
        rmse_pm = np.sqrt(mean_squared_error(y_true[:, 0], p_real[:, 0]))
        rmse_aqi = np.sqrt(mean_squared_error(y_true[:, 1], p_real[:, 1]))
        importances.append(
            {
                "Feature": col_name,
                "PM2.5_Delta_RMSE": round(float(max(0.0, rmse_pm - base_rmse_pm)), 4),
                "AQI_Delta_RMSE": round(float(max(0.0, rmse_aqi - base_rmse_aqi)), 4),
            }
        )
    df_imp = pd.DataFrame(importances).sort_values("PM2.5_Delta_RMSE", ascending=False).reset_index(drop=True)
    return df_imp
