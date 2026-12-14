"""Compact LSTM for hourly FX log realized volatility forecasting.

Matches proposal Section 4, Equations (7)-(8):
    (h_i, c_i) = LSTM(x_i, h_{i-1}, c_{i-1}),  i = t - N + 1 .. t
    y_hat_{t+1} = w^T Dropout(h_t) + b
Dropout is applied strictly to the final hidden state h_t (no activation on output).
"""

from __future__ import annotations

import torch
from torch import nn


class VolatilityLSTM(nn.Module):
    """Sequence-to-one compact LSTM with dropout on final hidden state and linear head."""

    def __init__(
        self,
        input_size: int = 7,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = dropout

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute next-hour standardized log-RV prediction from (B, N, input_size)."""
        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]  # Final layer hidden state at timestep t: shape (B, hidden_size)
        out = self.head(self.dropout(h_last))
        return out.squeeze(-1)


def count_parameters(model: nn.Module) -> dict[str, object]:
    """Return total, trainable, and per-parameter counts (for README/report)."""
    by_param = {name: int(p.numel()) for name, p in model.named_parameters()}
    total = int(sum(by_param.values()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {
        "total": total,
        "trainable": trainable,
        "by_parameter": by_param,
    }
