from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from dreamact.models import MLPChunkPolicy
from dreamact.utils.checkpoint import load_checkpoint
from dreamact.utils.metrics import evaluate_controller, policy_action


def load_policy(path: str, device: str = "cpu") -> MLPChunkPolicy:
    checkpoint = load_checkpoint(path, map_location=device)
    config = checkpoint["config"]
    policy = MLPChunkPolicy(chunk_len=config["chunk_len"], hidden_dim=config["hidden_dim"])
    policy.load_state_dict(checkpoint["model"])
    policy.to(device)
    policy.eval()
    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default="experiments/policy.pt")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", default="results/tables/policy_metrics.json")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = load_policy(args.policy, device=device)
    metrics = evaluate_controller(lambda state: policy_action(policy, state, device=device), args.episodes, args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()

