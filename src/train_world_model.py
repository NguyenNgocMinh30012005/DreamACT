from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from dreamact.config import merge_config
from dreamact.data import ChunkDataset, ensure_dataset
from dreamact.models import ProgressWorldModel
from dreamact.utils import seed_everything
from dreamact.utils.checkpoint import save_checkpoint


def train(config: dict) -> dict[str, float]:
    seed_everything(int(config["seed"]))
    device = "cuda" if torch.cuda.is_available() and config.get("device") == "cuda" else "cpu"
    arrays = ensure_dataset(
        config.get("dataset", "data/offline_chunks.npz"),
        episodes=int(config["episodes"]),
        chunk_len=int(config["chunk_len"]),
        seed=int(config["seed"]),
    )
    dataset = ChunkDataset(arrays)
    train_size = max(1, int(len(dataset) * 0.9))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(config["seed"]))
    loader = DataLoader(train_ds, batch_size=int(config["batch_size"]), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=int(config["batch_size"])) if val_size else []
    model = ProgressWorldModel(chunk_len=int(config["chunk_len"]), hidden_dim=int(config["hidden_dim"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
    last_loss = 0.0
    for _ in range(int(config["epochs"])):
        model.train()
        for batch in loader:
            output = model(batch["state"].to(device), batch["action_chunk"].to(device))
            progress_loss = F.mse_loss(output["progress"], batch["progress"].to(device))
            risk_loss = F.binary_cross_entropy(output["risk"], batch["risk"].to(device))
            loss = float(config["progress_weight"]) * progress_loss + float(config["risk_weight"]) * risk_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
    val_loss = 0.0
    count = 0
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            output = model(batch["state"].to(device), batch["action_chunk"].to(device))
            loss = F.mse_loss(output["progress"], batch["progress"].to(device))
            val_loss += float(loss.item())
            count += 1
    save_checkpoint(
        Path(config["output"]),
        {
            "model": model.state_dict(),
            "config": {
                "chunk_len": int(config["chunk_len"]),
                "hidden_dim": int(config["hidden_dim"]),
                "state_dim": 8,
                "action_dim": 2,
            },
            "train_loss": last_loss,
            "val_progress_loss": val_loss / max(count, 1),
        },
    )
    return {"train_loss": last_loss, "val_progress_loss": val_loss / max(count, 1), "num_samples": float(len(dataset))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/world_model.yaml")
    parser.add_argument("--output", default="experiments/world_model.pt")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--dataset", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {"output": args.output, "dataset": args.dataset}
    if args.quick:
        overrides.update({"episodes": 40, "epochs": 4, "batch_size": 64})
    config = merge_config(args.config, overrides)
    metrics = train(config)
    print(metrics)


if __name__ == "__main__":
    main()

