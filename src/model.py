from __future__ import annotations

import torch
from torch import nn


class GRURegressor(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        bidirectional: bool,
        dropout: float,
        fc_dims: list[int],
    ) -> None:
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=gru_dropout,
        )

        last_dim = hidden_size * (2 if bidirectional else 1)
        layers: list[nn.Module] = []
        for fc_dim in fc_dims:
            layers.append(nn.Linear(last_dim, fc_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last_dim = fc_dim
        layers.append(nn.Linear(last_dim, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, hidden = self.gru(x)
        if self.gru.bidirectional:
            final_state = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            final_state = hidden[-1]
        prediction = self.head(final_state)
        return prediction.squeeze(-1)
