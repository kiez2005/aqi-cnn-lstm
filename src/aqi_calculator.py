"""
Module tính toán chỉ số chất lượng không khí (AQI) chuẩn US EPA / VN_AQI
từ nồng độ 6 chất ô nhiễm: PM2.5, PM10, SO2, NO2, CO, O3.
"""

import numpy as np
import pandas as pd

# Bảng ngưỡng chuẩn US EPA (C_low, C_high, I_low, I_high)
# Lưu ý: Trong bộ dữ liệu Beijing Multi-Site, CO có đơn vị ug/m3 (1 mg/m3 = 1000 ug/m3, 1 ppm CO ~ 1145 ug/m3)
EPA_BREAKPOINTS = {
    "PM2.5": [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ],
    "PM10": [
        (0.0, 54.0, 0, 50),
        (55.0, 154.0, 51, 100),
        (155.0, 254.0, 101, 150),
        (255.0, 354.0, 151, 200),
        (355.0, 424.0, 201, 300),
        (425.0, 504.0, 301, 400),
        (505.0, 604.0, 401, 500),
    ],
    "SO2": [
        (0.0, 91.7, 0, 50),
        (91.8, 196.5, 51, 100),
        (196.6, 484.7, 101, 150),
        (484.8, 796.5, 151, 200),
        (796.6, 1582.5, 201, 300),
        (1582.6, 2106.5, 301, 400),
        (2106.6, 2630.5, 401, 500),
    ],
    "NO2": [
        (0.0, 99.6, 0, 50),
        (99.7, 188.0, 51, 100),
        (188.1, 676.8, 101, 150),
        (676.9, 1220.1, 151, 200),
        (1220.2, 2348.1, 201, 300),
        (2348.2, 3100.1, 301, 400),
        (3100.2, 3852.1, 401, 500),
    ],
    "CO": [
        # Đơn vị ug/m3
        (0.0, 5000.0, 0, 50),
        (5000.1, 10000.0, 51, 100),
        (10000.1, 14000.0, 101, 150),
        (14000.1, 17000.0, 151, 200),
        (17000.1, 34000.0, 201, 300),
        (34000.1, 46000.0, 301, 400),
        (46000.1, 57000.0, 401, 500),
    ],
    "O3": [
        # Đơn vị ug/m3
        (0.0, 100.0, 0, 50),
        (100.1, 160.0, 51, 100),
        (160.1, 215.0, 101, 150),
        (215.1, 265.0, 151, 200),
        (265.1, 800.0, 201, 300),
        (800.1, 1000.0, 301, 400),
        (1000.1, 1200.0, 401, 500),
    ],
}

AQI_CATEGORIES = [
    (0, 50, 0, "Tốt (Good)", "#00E400"),
    (51, 100, 1, "Trung bình (Moderate)", "#FFFF00"),
    (101, 150, 2, "Kém (Unhealthy for Sensitive)", "#FF7E00"),
    (151, 200, 3, "Xấu (Unhealthy)", "#FF0000"),
    (201, 300, 4, "Rất xấu (Very Unhealthy)", "#8F3F97"),
    (301, 500, 5, "Nguy hại (Hazardous)", "#7E0023"),
]


def compute_sub_index(values: np.ndarray, pollutant: str) -> np.ndarray:
    """Tính chỉ số AQI thành phần (Sub-Index) được vector hóa trên mảng NumPy."""
    bps = EPA_BREAKPOINTS[pollutant]
    vals = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    sub_aqi = np.zeros_like(vals)

    for c_low, c_high, i_low, i_high in bps:
        mask = (vals >= c_low) & (vals <= c_high)
        sub_aqi[mask] = ((i_high - i_low) / (c_high - c_low)) * (vals[mask] - c_low) + i_low

    # Trường hợp vượt ngưỡng cao nhất (> C_high cuối cùng)
    c_low, c_high, i_low, i_high = bps[-1]
    high_mask = vals > c_high
    sub_aqi[high_mask] = np.minimum(
        500.0,
        ((i_high - i_low) / (c_high - c_low)) * (vals[high_mask] - c_low) + i_low,
    )
    return sub_aqi


def calculate_aqi_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tính chỉ số AQI tổng hợp = max(IAQI_PM2.5, IAQI_PM10, IAQI_SO2, IAQI_NO2, IAQI_CO, IAQI_O3)
    và phân nhóm mức độ cảnh báo AQI_Level (0..5).
    """
    pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    sub_indices = []
    for pol in pollutants:
        if pol in df.columns:
            sub_idx = compute_sub_index(df[pol].values, pol)
            sub_indices.append(sub_idx)

    stacked = np.vstack(sub_indices)  # (6, N)
    df = df.copy()
    df["AQI"] = np.max(stacked, axis=0)
    df["AQI_Level"] = pd.cut(
        df["AQI"],
        bins=[-1, 50, 100, 150, 200, 300, 10000],
        labels=[0, 1, 2, 3, 4, 5],
    ).astype(int)
    return df


def aqi_to_level(aqi_values: np.ndarray) -> np.ndarray:
    """Chuyển đổi giá trị AQI liên tục sang nhãn phân loại 6 mức (0..5)."""
    vals = np.asarray(aqi_values)
    levels = np.zeros(len(vals), dtype=int)
    levels[(vals > 50) & (vals <= 100)] = 1
    levels[(vals > 100) & (vals <= 150)] = 2
    levels[(vals > 150) & (vals <= 200)] = 3
    levels[(vals > 200) & (vals <= 300)] = 4
    levels[vals > 300] = 5
    return levels
