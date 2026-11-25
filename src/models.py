"""
Kiến trúc các mô hình Học sâu cho bài toán Dự báo AQI và Bụi mịn PM2.5:
1. CNN1DModel (Baseline Deep Learning)
2. LSTMModel (Baseline Deep Learning)
3. GRUModel (Baseline Deep Learning)
4. CNNLSTMModel (Mô hình cốt lõi đề tài: Causal 1D-CNN + LSTM + Residual Skip)
5. CNNBiLSTMAttentionModel (Mô hình nâng cao đề xuất: Multi-Scale Causal 1D-CNN + BiLSTM + Temporal Attention + Highway AR-Skip)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """
    Tích chập nhân quả 1 chiều (Causal 1D Convolution):
    Chỉ đệm 0 ở biên trái (quá khứ) với độ dài (kernel_size - 1), tuyệt đối không đệm 0 ở biên phải (tương lai t+1),
    giúp bảo toàn nguyên vẹn tín hiệu tại bước thời gian hiện tại t.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class TemporalAttention(nn.Module):
    """Cơ chế Temporal Attention giúp mô hình tự động gán trọng số cho các bước thời gian quan trọng."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1, bias=False),
        )

    def forward(self, lstm_out: torch.Tensor):
        scores = self.attn(lstm_out)  # (batch_size, seq_len, 1)
        weights = F.softmax(scores, dim=1)  # (batch_size, seq_len, 1)
        context = torch.sum(weights * lstm_out, dim=1)  # (batch_size, hidden_dim)
        return context, weights.squeeze(-1)


class CNN1DModel(nn.Module):
    """Mô hình 1D-CNN thuần túy."""

    def __init__(self, input_dim: int, output_dim: int = 2, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv_net = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor):
        feat = self.conv_net(x.transpose(1, 2)).squeeze(-1)
        return self.head(feat)


class LSTMModel(nn.Module):
    """Mô hình LSTM thuần túy."""

    def __init__(self, input_dim: int, output_dim: int = 2, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class GRUModel(nn.Module):
    """Mô hình GRU thuần túy."""

    def __init__(self, input_dim: int, output_dim: int = 2, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class CNNLSTMModel(nn.Module):
    """
    Mô hình lai CNN-LSTM với Causal 1D-CNN & Residual Connection:
    - Khối Causal 1D-CNN trích xuất tương quan đa biến (Chất ô nhiễm + Khí tượng) mà không làm nhiễu biên phải t.
    - Khối LSTM học phụ thuộc chuỗi thời gian dài hạn.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 2,
        cnn_channels: int = 64,
        lstm_hidden: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.cnn = nn.Sequential(
            CausalConv1d(input_dim, cnn_channels, kernel_size=3),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(cnn_channels, cnn_channels, kernel_size=3),
            nn.GELU(),
        )
        self.res_proj = nn.Linear(input_dim, cnn_channels)
        self.lstm = nn.LSTM(
            cnn_channels,
            lstm_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.GELU(),
            nn.Linear(lstm_hidden // 2, output_dim),
        )
        self.ar_skip = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor):
        # x: (B, T, F)
        c_out = self.cnn(x.transpose(1, 2)).transpose(1, 2) + self.res_proj(x)
        l_out, _ = self.lstm(c_out)
        return self.head(l_out[:, -1, :]) + self.ar_skip(x[:, -1, :])


class CNNBiLSTMAttentionModel(nn.Module):
    """
    Mô hình nâng cao đề xuất (10 điểm Học máy nâng cao):
    Multi-Scale Causal 1D-CNN + Residual Connection + BiLSTM + Temporal Attention + Autoregressive Highway.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 2,
        cnn_channels: int = 64,
        lstm_hidden: int = 64,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        half_ch = cnn_channels // 2
        self.conv_k3 = nn.Sequential(
            CausalConv1d(input_dim, half_ch, kernel_size=3),
            nn.GELU(),
        )
        self.conv_k5 = nn.Sequential(
            CausalConv1d(input_dim, half_ch, kernel_size=5),
            nn.GELU(),
        )
        self.conv_fuse = nn.Sequential(
            CausalConv1d(cnn_channels, cnn_channels, kernel_size=3),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.input_proj = nn.Linear(input_dim, cnn_channels)

        self.bilstm = nn.LSTM(
            cnn_channels,
            lstm_hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = TemporalAttention(lstm_hidden * 2)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden * 2 + cnn_channels, lstm_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, output_dim),
        )
        # Highway Autoregressive Skip từ bước thời gian gần nhất (t và t-1)
        self.ar_highway = nn.Linear(input_dim * 2, output_dim)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        # x: (B, T, F)
        x_t = x.transpose(1, 2)  # (B, F, T)
        c3 = self.conv_k3(x_t)
        c5 = self.conv_k5(x_t)
        c_cat = torch.cat([c3, c5], dim=1)
        c_fused = self.conv_fuse(c_cat).transpose(1, 2)  # (B, T, cnn_channels)

        seq_feat = c_fused + self.input_proj(x)

        lstm_out, _ = self.bilstm(seq_feat)
        context, attn_weights = self.attention(lstm_out)

        combined = torch.cat([context, seq_feat[:, -1, :]], dim=-1)
        ar_in = torch.cat([x[:, -1, :], x[:, -2, :]], dim=-1)
        out = self.head(combined) + self.ar_highway(ar_in)

        if return_attention:
            return out, attn_weights
        return out
