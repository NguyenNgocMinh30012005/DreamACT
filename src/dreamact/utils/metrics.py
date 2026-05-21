from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch

from dreamact.envs.pusht_lite import PushTLiteEnv


Controller = Callable[[np.ndarray], np.ndarray]


def evaluate_controller(
    controller: Controller,
    episodes: int = 20,
    seed: int = 17,
    max_steps: int = 64,
    capture_episode: bool = False,
) -> dict[str, float | list[np.ndarray]]:
    successes = []
    progresses = []
    returns = []
    latencies_ms = []
    frames: list[np.ndarray] = []
    for episode_idx in range(episodes):
        env = PushTLiteEnv(max_steps=max_steps, seed=seed + episode_idx)
        state = env.reset(seed + episode_idx)
        total_reward = 0.0
        done = False
        if capture_episode and episode_idx == 0:
            frames.append(env.render())
        while not done:
            start = time.perf_counter()
            action = controller(state)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)
            state, reward, done, info = env.step(action)
            total_reward += reward
            if capture_episode and episode_idx == 0:
                frames.append(env.render())
        successes.append(info["success"])
        progresses.append(info["progress"])
        returns.append(total_reward)
    result: dict[str, float | list[np.ndarray]] = {
        "success_rate": float(np.mean(successes)),
        "final_progress": float(np.mean(progresses)),
        "average_return": float(np.mean(returns)),
        "latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
    }
    if capture_episode:
        result["frames"] = frames
    return result


@torch.no_grad()
def policy_action(policy: torch.nn.Module, state: np.ndarray, device: str = "cpu") -> np.ndarray:
    state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
    action_chunk = policy(state_tensor)[0]
    return action_chunk[0].detach().cpu().numpy()

