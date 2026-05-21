from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dreamact.candidates import GaussianCandidateGenerator
from dreamact.models import MLPChunkPolicy, ProgressWorldModel
from dreamact.reranker import WorldModelReranker
from dreamact.utils.checkpoint import load_checkpoint
from dreamact.utils.metrics import evaluate_controller, policy_action
from dreamact.utils.visualization import save_gif


def load_policy(path: str, device: str) -> MLPChunkPolicy:
    checkpoint = load_checkpoint(path, map_location=device)
    config = checkpoint["config"]
    model = MLPChunkPolicy(chunk_len=config["chunk_len"], hidden_dim=config["hidden_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def load_world_model(path: str, device: str) -> ProgressWorldModel:
    checkpoint = load_checkpoint(path, map_location=device)
    config = checkpoint["config"]
    model = ProgressWorldModel(chunk_len=config["chunk_len"], hidden_dim=config["hidden_dim"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


@torch.no_grad()
def policy_chunk(policy: MLPChunkPolicy, state, device: str) -> torch.Tensor:
    state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
    return policy(state_tensor)[0].detach().cpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="experiments/policy.pt")
    parser.add_argument("--world-model", default="experiments/world_model.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-candidates", type=int, default=8)
    parser.add_argument("--candidate-sigma", type=float, default=0.18)
    parser.add_argument("--risk-weight", type=float, default=0.15)
    parser.add_argument("--output", default="results/tables/rerank_metrics.json")
    parser.add_argument("--make-gif", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_policy(args.policy, device=device)
    world_model = load_world_model(args.world_model, device=device)
    generator = GaussianCandidateGenerator(args.num_candidates, args.candidate_sigma)
    reranker = WorldModelReranker(world_model, generator, args.risk_weight, device=device)

    baseline = evaluate_controller(lambda state: policy_action(policy, state, device=device), args.episodes, args.seed)

    def reranked_action(state):
        base = policy_chunk(policy, state, device)
        selected, _ = reranker.select(torch.from_numpy(state).float(), base)
        return selected[0].numpy()

    reranked = evaluate_controller(reranked_action, args.episodes, args.seed, capture_episode=args.make_gif)
    frames = reranked.pop("frames", None)
    metrics = {"baseline": baseline, "world_model_rerank": reranked}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.make_gif and frames:
        save_gif(frames, "results/videos/dreamact_rerank.gif")
    print(metrics)


if __name__ == "__main__":
    main()

