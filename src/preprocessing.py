"""
Pipeline Tiền xử lý dữ liệu & Kỹ thuật đặc trưng (Feature Engineering)
cho bộ dữ liệu Beijing Multi-Site Air-Quality Dataset (UCI / Kaggle).
Bao gồm:
- Nội suy chuỗi thời gian (Time-series interpolation)
- Phân rã vector gió khí tượng (Wind Vector Decomposition: Wx, Wy)
- Mã hóa chu kỳ thời gian (Cyclical Time Encoding: sin/cos của Giờ, Tháng)
- Đặc trưng Không gian - Thời gian (Spatio-Temporal features từ các trạm lân cận)
- Tính chỉ số AQI chuẩn US EPA và chia tập Train/Val/Test theo thứ tự thời gian (70/15/15)
"""

import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.aqi_calculator import calculate_aqi_dataframe

COMPASS_TO_DEG = {
    "N": 0.0,
    "NNE": 22.5,
    "NE": 45.0,
    "ENE": 67.5,
    "E": 90.0,
    "ESE": 112.5,
    "SE": 135.0,
    "SSE": 157.5,
    "S": 180.0,
    "SSW": 202.5,
    "SW": 225.0,
    "WSW": 247.5,
    "W": 270.0,
    "WNW": 292.5,
    "NW": 315.0,
    "NNW": 337.5,
}

POLLUTANT_COLS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
METEO_COLS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM", "Wx", "Wy"]
TIME_COLS = ["hour_sin", "hour_cos", "month_sin", "month_cos"]


def find_station_csvs(raw_dir: str) -> Dict[str, str]:
    """Tìm tất cả file CSV của 12 trạm quan trắc trong thư mục data/raw."""
    pattern = os.path.join(raw_dir, "**", "PRSA_Data_*.csv")
    files = glob.glob(pattern, recursive=True)
    station_map = {}
    for f in files:
        base = os.path.basename(f)
        parts = base.split("_")
        if len(parts) >= 3:
            station_name = parts[2]
            station_map[station_name] = f
    return station_map


def clean_single_station(csv_path: str) -> pd.DataFrame:
    """Đọc và nội suy dữ liệu khuyết cho 1 trạm quan trắc."""
    df = pd.read_csv(csv_path)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values("datetime").reset_index(drop=True)

    num_cols = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].interpolate(method="linear", limit_direction="both").ffill().bfill()

    # Xử lý hướng gió (wd) -> Vector gió (Wx, Wy)
    deg = df["wd"].map(COMPASS_TO_DEG).interpolate(method="linear", limit_direction="both").fillna(0.0)
    rad = np.deg2rad(deg)
    df["Wx"] = df["WSPM"] * np.cos(rad)
    df["Wy"] = df["WSPM"] * np.sin(rad)

    # Mã hóa thời gian chu kỳ
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)

    # Tính chỉ số AQI và mức độ cảnh báo AQI_Level
    df = calculate_aqi_dataframe(df)
    return df


def load_and_prepare_dataset(
    raw_dir: str,
    target_station: str = "Aotizhongxin",
    neighbor_stations: Optional[List[str]] = None,
    include_meteo: bool = True,
    include_neighbors: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Chuẩn bị bảng dữ liệu hoàn chỉnh cho trạm mục tiêu, tích hợp:
    - 6 chất ô nhiễm + Chỉ số AQI
    - 7 biến khí tượng (TEMP, PRES, DEWP, RAIN, WSPM, Wx, Wy)
    - 4 đặc trưng thời gian chu kỳ (hour_sin/cos, month_sin/cos)
    - Đặc trưng trạm lân cận (Spatio-Temporal features) nếu bật include_neighbors.
    """
    station_map = find_station_csvs(raw_dir)
    if target_station not in station_map:
        raise FileNotFoundError(f"Không tìm thấy trạm {target_station} trong {raw_dir}. Các trạm có sẵn: {list(station_map.keys())}")

    df_main = clean_single_station(station_map[target_station])

    feature_cols = POLLUTANT_COLS + ["AQI"]
    if include_meteo:
        feature_cols += METEO_COLS
    feature_cols += TIME_COLS

    if neighbor_stations is None:
        neighbor_stations = ["Dongsi", "Guanyuan"]

    if include_neighbors:
        for nb in neighbor_stations:
            if nb in station_map and nb != target_station:
                df_nb = clean_single_station(station_map[nb])
                nb_col_pm = f"PM2.5_{nb}"
                nb_col_aqi = f"AQI_{nb}"
                df_main[nb_col_pm] = df_nb["PM2.5"].values
                df_main[nb_col_aqi] = df_nb["AQI"].values
                feature_cols += [nb_col_pm, nb_col_aqi]

    return df_main, feature_cols


def create_sliding_windows(
    data_x: np.ndarray,
    data_y: np.ndarray,
    lookback: int = 24,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tạo cửa sổ trượt (Sliding Window) cho bài toán dự báo chuỗi thời gian:
    Input: (N_samples, lookback, n_features)
    Output: Giá trị mục tiêu tại thời điểm t + horizon - 1
    """
    xs, ys = [], []
    n = len(data_x)
    max_idx = n - lookback - horizon + 1
    for i in range(max_idx):
        xs.append(data_x[i : i + lookback])
        ys.append(data_y[i + lookback + horizon - 1])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def prepare_splits(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_cols: List[str] = ["PM2.5", "AQI"],
    lookback: int = 24,
    horizon: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
):
    """
    Chia tập Train / Validation / Test theo đúng trình tự thời gian (Chronological Split)
    và chuẩn hóa StandardScaler chỉ fit trên tập Train để chống rò rỉ dữ liệu (No Data Leakage).
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    raw_x = df[feature_cols].values.astype(np.float32)
    raw_y = df[target_cols].values.astype(np.float32)
    timestamps = df["datetime"].values

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()

    scaler_x.fit(raw_x[:train_end])
    scaler_y.fit(raw_y[:train_end])

    norm_x = scaler_x.transform(raw_x)
    norm_y = scaler_y.transform(raw_y)

    X_train, y_train = create_sliding_windows(norm_x[:train_end], norm_y[:train_end], lookback, horizon)
    X_val, y_val = create_sliding_windows(norm_x[train_end - lookback : val_end], norm_y[train_end - lookback : val_end], lookback, horizon)
    X_test, y_test = create_sliding_windows(norm_x[val_end - lookback :], norm_y[val_end - lookback :], lookback, horizon)

    test_dates = timestamps[val_end + horizon - 1 :]

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
        "test_dates": test_dates,
        "feature_cols": feature_cols,
        "target_cols": target_cols,
    }
