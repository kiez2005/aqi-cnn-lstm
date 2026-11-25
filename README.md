# 🌫️ Dự Báo Chỉ Số Chất Lượng Không Khí (AQI) và Bụi Mịn ($\text{PM}_{2.5}$) Bằng Mô Hình Học Sâu Lai CNN-LSTM & CNN-BiLSTM-Attention

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5%2Bcu121-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Beijing%20Multi--Site-success.svg)](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)

Dự án nghiên cứu và triển khai hệ thống dự báo đồng thời nồng độ bụi mịn **$\text{PM}_{2.5}$** ($\mu\text{g/m}^3$) và chỉ số chất lượng không khí tổng hợp **$\text{AQI}$** (theo chuẩn **US EPA / VN_AQI**) sử dụng kiến trúc mạng học sâu lai **Causal 1D-CNN + LSTM (`CNN-LSTM`)** và biến thể nâng cao **Multi-Scale Causal 1D-CNN + BiLSTM + Temporal Attention (`CNN-BiLSTM-Attention`)**.

---

## 📌 1. Tổng Quan Bài Toán & Đóng Góp Chính

Nồng độ bụi mịn $\text{PM}_{2.5}$ và chỉ số $\text{AQI}$ trong đô thị biến thiên phi tuyến phức tạp, chịu sự chi phối của:
1. **Tương tác hóa học – vật lý đa biến**: Giữa 6 chất ô nhiễm chính ($\text{PM}_{2.5}, \text{PM}_{10}, \text{SO}_2, \text{NO}_2, \text{CO}, \text{O}_3$) và các điều kiện khí tượng (nhiệt độ, áp suất, độ ẩm/điểm sương, lượng mưa, tốc độ và hướng gió).
2. **Sự lan truyền không gian (Spatial Transport)**: Bụi mịn khuếch tán theo chiều gió từ các khu vực/trạm quan trắc lân cận.
3. **Tính phụ thuộc thời gian dài hạn (Temporal Dependencies)**: Quy luật chu kỳ sinh hoạt ngày – đêm (24 giờ) và biến thiên theo mùa.

### Các điểm nổi bật của hệ thống:
* **Kỹ thuật đặc trưng Không gian – Thời gian (22 đặc trưng)**: Tự động tính chỉ số $\text{AQI}$ và 6 mức cảnh báo chuẩn US EPA từ 6 chất ô nhiễm, phân rã hướng gió và tốc độ gió thành vector vận tốc khí tượng $(W_x, W_y)$, mã hóa thời gian chu kỳ $\sin/\cos$ và tích hợp đặc trưng lan truyền từ các trạm quan trắc lân cận.
* **Cải tiến kiến trúc với Tích chập nhân quả (`Causal 1D-CNN`) & Kết nối tắt tự hồi quy (`Autoregressive Highway`)**: Loại bỏ hoàn toàn hiện tượng nhiễu số $0$ tại biên thời gian hiện tại $t$ của phép đệm đối xứng (`padding=1` thông thường), kết hợp nhánh tích chập đa tỷ lệ ($k=3, k=5$), mạng `BiLSTM` hai chiều và cơ chế `Temporal Attention`.
* **Hệ thống thực nghiệm toàn diện**: So sánh định lượng trên **7 mô hình** (`Random Forest`, `XGBoost`, `1D-CNN`, `GRU`, `LSTM`, `CNN-LSTM`, `CNN-BiLSTM-Attention`), thực hiện **2 kịch bản Ablation Study** (nhóm đặc trưng & dự báo đa tầm nhìn $t+1\text{h} \to t+24\text{h}$) và giải thích mô hình bằng **Explainable AI (Permutation Importance & Attention Weights)**.
* **Ứng dụng Web Demo trực quan**: Dashboard tương tác thời gian thực xây dựng bằng **Streamlit**.

---

## 📊 2. Bộ Dữ Liệu & Hệ Thống 22 Đặc Trưng Đầu Vào

* **Nguồn dữ liệu**: [UCI Beijing Multi-Site Air-Quality Dataset](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data) (2013–2017), gồm **35.064 bản ghi theo giờ** cho mỗi trạm quan trắc (tổng cộng 420.768 bản ghi trên 12 trạm).
* **Trạm mục tiêu**: `Aotizhongxin` (kết hợp đặc trưng không gian từ 2 trạm lân cận `Dongsi` và `Guanyuan`).
* **Phân chia tập dữ liệu theo đúng trình tự thời gian (Chronological Split - Không rò rỉ dữ liệu)**:
  * **Tập Huấn luyện (Train - 70%)**: 24.544 giờ (`StandardScaler` chỉ `fit` trên tập Train).
  * **Tập Kiểm định (Validation - 15%)**: 5.260 giờ.
  * **Tập Kiểm thử (Test - 15%)**: 5.260 giờ.

| Nhóm đặc trưng | Số biến | Danh sách các biến chi tiết |
| :--- | :---: | :--- |
| **1. Chất ô nhiễm & AQI tại trạm mục tiêu** | 7 | `PM2.5`, `PM10`, `SO2`, `NO2`, `CO`, `O3`, `AQI` |
| **2. Biến Khí tượng & Vector Gió** | 7 | `TEMP` (Nhiệt độ), `PRES` (Áp suất), `DEWP` (Điểm sương), `RAIN` (Lượng mưa), `WSPM` (Tốc độ gió), `Wx`, `Wy` |
| **3. Chu kỳ Thời gian (Cyclical Encoding)** | 4 | `hour_sin`, `hour_cos`, `month_sin`, `month_cos` |
| **4. Tương quan Không gian Đa trạm** | 4 | `PM2.5_Dongsi`, `AQI_Dongsi`, `PM2.5_Guanyuan`, `AQI_Guanyuan` |

![Phân tích tương quan và tính mùa vụ](results/figures/01_eda_correlation_heatmap.png)

---

## 🧠 3. Kiến Trúc Mô Hình Đề Xuất

```mermaid
flowchart LR
    A["Chuỗi đầu vào 24h<br/>X ∈ R^(24 × 22)"] --> B1["Causal Conv1D (k=3)<br/>Biến động cục bộ 3h"]
    A --> B2["Causal Conv1D (k=5)<br/>Biến động khí tượng 5h"]
    A --> R1["Linear Residual"]
    A --> AR["Autoregressive Highway<br/>(x_t, x_{t-1})"]
    B1 --> C["Concat & Causal Conv1D Fuse"]
    B2 --> C
    C --> D["Cộng Residual (+)"]
    R1 --> D
    D --> E["Bidirectional LSTM (2 Layers)<br/>Học phụ thuộc dài hạn"]
    E --> F["Temporal Attention<br/>α_t = softmax(v^T tanh(W h_t))"]
    D --> G["Concat Context + Last State"]
    F --> G
    G --> H["MLP Head + Highway (+)"]
    AR --> H
    H --> O["Dự báo đồng thời<br/>[PM2.5, AQI]"]
```

---

## 🏆 4. Kết Quả Thực Nghiệm Trên Tập Kiểm Thử

### 4.1. So sánh 7 Mô hình (Dự báo $t+1\text{h}$, Cửa sổ nhìn lại $T_{in} = 24\text{h}$)

| Mô hình | $\text{PM}_{2.5}$ RMSE ($\downarrow$) | $\text{PM}_{2.5}$ MAE ($\downarrow$) | $\text{PM}_{2.5}$ $R^2$ ($\uparrow$) | $\text{PM}_{2.5}$ Peak RMSE ($\downarrow$) | AQI RMSE ($\downarrow$) | AQI MAE ($\downarrow$) | AQI Peak RMSE ($\downarrow$) | Độ chính xác Mức AQI ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | 19.633 | 10.404 | 0.9554 | 26.947 | 19.875 | 11.914 | 21.153 | 80.02% |
| **XGBoost** | 19.583 | 9.904 | 0.9556 | 27.518 | 18.475 | 11.227 | 19.650 | 81.14% |
| **1D-CNN** | 19.625 | 11.870 | 0.9554 | 26.484 | 20.982 | 14.560 | 22.278 | 73.19% |
| **GRU** | 18.046 | 9.722 | 0.9623 | 25.100 | 18.120 | 11.369 | 19.696 | 80.10% |
| **LSTM** | 17.800 | 9.566 | 0.9633 | 24.907 | 18.141 | 11.429 | 19.992 | 79.62% |
| **CNN-LSTM** | **17.665** | **9.603** | **0.9639** | **24.376** | **18.167** | **11.336** | **19.813** | **80.34%** |
| **CNN-BiLSTM-Attention** | **17.597** | **9.710** | **0.9641** | **24.006** | **18.322** | **11.507** | **19.561** | **80.36%** |

![So sánh hiệu năng 7 mô hình](results/figures/02_model_comparison_bars.png)

![Dự báo chuỗi thời gian 10 ngày cao điểm](results/figures/03_forecast_vs_actual_timeseries.png)

![Ma trận nhầm lẫn 6 mức cảnh báo AQI](results/figures/06_aqi_confusion_matrix.png)

---

### 4.2. Thực nghiệm Ablation Study & Dự báo Đa tầm nhìn ($t+1\text{h} \to t+24\text{h}$)

| Tổ hợp Đặc trưng Đầu vào (`CNN-BiLSTM-Attention`) | Số biến | $\text{PM}_{2.5}$ RMSE ($\downarrow$) | $\text{PM}_{2.5}$ $R^2$ ($\uparrow$) | AQI RMSE ($\downarrow$) | Mức giảm RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Chỉ dùng Chất ô nhiễm tại trạm** | 7 | 19.110 | 0.9577 | 19.686 | Mốc cơ sở |
| **2. + Biến Khí tượng & Chu kỳ Thời gian** | 18 | 18.428 | 0.9607 | 19.062 | **-3.57%** |
| **3. + Không gian Đa trạm (Full Spatio-Temporal)** | 22 | **17.597** | **0.9641** | **18.322** | **-7.92%** |

![Kết quả Ablation Study](results/figures/04_ablation_studies.png)

---

### 4.3. Giải thích Mô hình Học sâu (Explainable AI - XAI)

![Giải thích mô hình XAI](results/figures/05_xai_attention_and_importance.png)

---

## 📁 5. Cấu Trúc Thư Mục Dự Án

```text
aqi_cnn_lstm/
├── data/
│   ├── raw/                        # Dữ liệu CSV gốc của 12 trạm quan trắc (UCI Beijing Multi-Site)
│   └── processed/                  # Dữ liệu sau nội suy, tạo vector gió, tính AQI & ghép đa trạm
├── models/                         # Trọng số mô hình PyTorch (.pt) đã huấn luyện
│   ├── cnn_1d.pt
│   ├── lstm.pt
│   ├── gru.pt
│   ├── cnn_lstm.pt
│   └── cnn_bilstm_attention.pt
├── results/
│   ├── figures/                    # 6 biểu đồ phân tích chất lượng cao (.png)
│   ├── model_comparison.csv        # Bảng so sánh kết quả 7 mô hình
│   ├── ablation_features.csv       # Kết quả Ablation Study 1 (Nhóm đặc trưng)
│   ├── ablation_horizons.csv       # Kết quả Ablation Study 2 (Đa tầm nhìn t+1h -> t+24h)
│   ├── feature_importance.csv      # Độ quan trọng của 22 biến đầu vào (Permutation Importance)
│   └── summary_report.json         # Tổng hợp thông số và lịch sử huấn luyện
├── src/
│   ├── aqi_calculator.py           # Tính chỉ số AQI & phân loại 6 ngưỡng cảnh báo chuẩn US EPA
│   ├── preprocessing.py            # Tiền xử lý, nội suy, phân rã vector gió, tạo Sliding Window
│   ├── models.py                   # Kiến trúc 1D-CNN, LSTM, GRU, CNN-LSTM, CNN-BiLSTM-Attention
│   ├── train_eval.py               # Pipeline huấn luyện PyTorch/ML, tính độ đo & XAI
│   └── visualize.py                # Xuất 6 biểu đồ trực quan hóa
├── AQI_CNN_LSTM_Full_Notebook.ipynb # Jupyter Notebook tổng hợp toàn bộ quy trình
├── run_all_experiments.py          # Script chạy toàn bộ thực nghiệm, Ablation Study & xuất biểu đồ
├── app.py                          # Ứng dụng Web Demo tương tác bằng Streamlit
├── requirements.txt                # Danh sách thư viện Python cần thiết
└── README.md                       # Tài liệu hướng dẫn dự án
```

---

## 🚀 6. Hướng Dẫn Cài Đặt & Sử Dụng

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Bước 2: Chạy lại toàn bộ pipeline huấn luyện & xuất biểu đồ (Tùy chọn)
*(Lưu ý: Trọng số mô hình đã huấn luyện và kết quả thực nghiệm đã được lưu sẵn trong thư mục `models/` và `results/`)*
```bash
python run_all_experiments.py
```

### Bước 3: Khởi chạy giao diện Web Demo (Streamlit Dashboard)
```bash
streamlit run app.py
```
Sau khi chạy lệnh, truy cập địa chỉ `http://localhost:8501` trên trình duyệt để tương tác trực tiếp với hệ thống dự báo.
