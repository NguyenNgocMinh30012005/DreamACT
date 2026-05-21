from __future__ import annotations

import torch


class GaussianCandidateGenerator:
    def __init__(
        self,
        num_candidates: int = 8,
        sigma: float = 0.18,
        action_low: float = -1.0,
        action_high: float = 1.0,
    ) -> None:
        if num_candidates < 1:
            raise ValueError("num_candidates must be >= 1")
        self.num_candidates = num_candidates
        self.sigma = sigma
        self.action_low = action_low
        self.action_high = action_high

    def generate(self, base_action_chunk: torch.Tensor) -> torch.Tensor:
        candidates = [base_action_chunk]
        for _ in range(self.num_candidates - 1):
            noise = torch.randn_like(base_action_chunk) * self.sigma
            candidates.append(torch.clamp(base_action_chunk + noise, self.action_low, self.action_high))
        return torch.stack(candidates, dim=0)

