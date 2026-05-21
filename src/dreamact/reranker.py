from __future__ import annotations

import torch

from dreamact.candidates import GaussianCandidateGenerator
from dreamact.models.world_model import ProgressWorldModel


class WorldModelReranker:
    def __init__(
        self,
        world_model: ProgressWorldModel,
        candidate_generator: GaussianCandidateGenerator,
        risk_weight: float = 0.15,
        device: str = "cpu",
    ) -> None:
        self.world_model = world_model.to(device)
        self.candidate_generator = candidate_generator
        self.risk_weight = risk_weight
        self.device = device

    @torch.no_grad()
    def select(self, state: torch.Tensor, base_action_chunk: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        self.world_model.eval()
        candidates = self.candidate_generator.generate(base_action_chunk.detach().cpu())
        state_batch = state.detach().cpu().unsqueeze(0).repeat(candidates.shape[0], 1).to(self.device)
        output = self.world_model(state_batch, candidates.to(self.device))
        scores = output["progress"] - self.risk_weight * output["risk"]
        best_idx = int(torch.argmax(scores).item())
        details = {
            "scores": scores.detach().cpu(),
            "progress": output["progress"].detach().cpu(),
            "risk": output["risk"].detach().cpu(),
        }
        return candidates[best_idx].detach().cpu(), details

