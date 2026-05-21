from __future__ import annotations

import torch
from torch import nn


class ProgressWorldModel(nn.Module):
    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 2,
        chunk_len: int = 4,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.chunk_len = chunk_len
        input_dim = state_dim + action_dim * chunk_len
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.progress_head = nn.Linear(hidden_dim, 1)
        self.risk_head = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor, action_chunk: torch.Tensor) -> dict[str, torch.Tensor]:
        if action_chunk.ndim == 3:
            action_flat = action_chunk.flatten(start_dim=-2)
        else:
            action_flat = action_chunk
        x = torch.cat([state, action_flat], dim=-1)
        hidden = self.trunk(x)
        progress = torch.sigmoid(self.progress_head(hidden)).squeeze(-1)
        risk = torch.sigmoid(self.risk_head(hidden)).squeeze(-1)
        return {"progress": progress, "risk": risk}

