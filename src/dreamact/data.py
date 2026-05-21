from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from dreamact.envs.pusht_lite import PushTLiteEnv, expert_action


@dataclass
class ChunkArrays:
    state: np.ndarray
    action_chunk: np.ndarray
    next_state: np.ndarray
    progress: np.ndarray
    risk: np.ndarray


def generate_episodes(
    num_episodes: int,
    seed: int = 7,
    max_steps: int = 64,
    action_noise: float = 0.05,
) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    env = PushTLiteEnv(max_steps=max_steps, seed=seed)
    episodes: list[dict[str, np.ndarray]] = []
    for episode_idx in range(num_episodes):
        state = env.reset(seed + episode_idx)
        states = [state]
        actions = []
        rewards = []
        progresses = [env.progress()]
        for _ in range(max_steps):
            action = expert_action(state)
            action = np.clip(action + rng.normal(0.0, action_noise, size=2), -1.0, 1.0).astype(np.float32)
            state, reward, done, info = env.step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            progresses.append(info["progress"])
            if done:
                break
        episodes.append(
            {
                "states": np.asarray(states, dtype=np.float32),
                "actions": np.asarray(actions, dtype=np.float32),
                "rewards": np.asarray(rewards, dtype=np.float32),
                "progress": np.asarray(progresses, dtype=np.float32),
            }
        )
    return episodes


def build_chunk_arrays(episodes: list[dict[str, np.ndarray]], chunk_len: int = 4) -> ChunkArrays:
    states: list[np.ndarray] = []
    chunks: list[np.ndarray] = []
    next_states: list[np.ndarray] = []
    progress_targets: list[float] = []
    risk_targets: list[float] = []
    for episode in episodes:
        ep_states = episode["states"]
        ep_actions = episode["actions"]
        ep_progress = episode["progress"]
        if len(ep_actions) < chunk_len:
            continue
        for idx in range(len(ep_actions) - chunk_len + 1):
            chunk = ep_actions[idx : idx + chunk_len]
            states.append(ep_states[idx])
            chunks.append(chunk)
            next_states.append(ep_states[idx + chunk_len])
            progress_targets.append(float(ep_progress[idx + chunk_len]))
            action_energy = float(np.mean(np.linalg.norm(chunk, axis=-1)))
            risk_targets.append(float(action_energy > 0.92))
    return ChunkArrays(
        state=np.asarray(states, dtype=np.float32),
        action_chunk=np.asarray(chunks, dtype=np.float32),
        next_state=np.asarray(next_states, dtype=np.float32),
        progress=np.asarray(progress_targets, dtype=np.float32),
        risk=np.asarray(risk_targets, dtype=np.float32),
    )


def save_arrays(path: str | Path, arrays: ChunkArrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        state=arrays.state,
        action_chunk=arrays.action_chunk,
        next_state=arrays.next_state,
        progress=arrays.progress,
        risk=arrays.risk,
    )


def load_arrays(path: str | Path) -> ChunkArrays:
    data = np.load(path)
    return ChunkArrays(
        state=data["state"].astype(np.float32),
        action_chunk=data["action_chunk"].astype(np.float32),
        next_state=data["next_state"].astype(np.float32),
        progress=data["progress"].astype(np.float32),
        risk=data["risk"].astype(np.float32),
    )


def ensure_dataset(
    path: str | Path,
    episodes: int,
    chunk_len: int,
    seed: int,
    max_steps: int = 64,
) -> ChunkArrays:
    path = Path(path)
    if path.exists():
        arrays = load_arrays(path)
        if arrays.action_chunk.shape[1] == chunk_len:
            return arrays
    generated = generate_episodes(episodes, seed=seed, max_steps=max_steps)
    arrays = build_chunk_arrays(generated, chunk_len=chunk_len)
    save_arrays(path, arrays)
    return arrays


class ChunkDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, arrays: ChunkArrays) -> None:
        self.arrays = arrays

    def __len__(self) -> int:
        return int(self.arrays.state.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "state": torch.from_numpy(self.arrays.state[idx]),
            "action_chunk": torch.from_numpy(self.arrays.action_chunk[idx]),
            "next_state": torch.from_numpy(self.arrays.next_state[idx]),
            "progress": torch.tensor(self.arrays.progress[idx], dtype=torch.float32),
            "risk": torch.tensor(self.arrays.risk[idx], dtype=torch.float32),
        }

