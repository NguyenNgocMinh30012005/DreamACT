from __future__ import annotations

import torch
from torch import nn


class MLPChunkPolicy(nn.Module):
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 2,
        chunk_len: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, chunk_len * action_dim),
            nn.Tanh(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        flat = self.net(state)
        return flat.view(*state.shape[:-1], self.chunk_len, self.action_dim)

