from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PushState:
    robot: np.ndarray
    block: np.ndarray
    target: np.ndarray


class PushTLiteEnv:
    """Small continuous pushing task used as a local PushT proxy."""

    state_dim = 8
    action_dim = 2

    def __init__(
        self,
        max_steps: int = 64,
        action_scale: float = 0.08,
        contact_radius: float = 0.22,
        push_strength: float = 0.85,
        goal_radius: float = 0.08,
        seed: int | None = None,
    ) -> None:
        self.max_steps = max_steps
        self.action_scale = action_scale
        self.contact_radius = contact_radius
        self.push_strength = push_strength
        self.goal_radius = goal_radius
        self.rng = np.random.default_rng(seed)
        self.steps = 0
        self.initial_distance = 1.0
        self.state_obj = PushState(
            robot=np.zeros(2, dtype=np.float32),
            block=np.zeros(2, dtype=np.float32),
            target=np.zeros(2, dtype=np.float32),
        )

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.steps = 0
        block = self.rng.uniform(-0.45, 0.45, size=2).astype(np.float32)
        target = self.rng.uniform(-0.75, 0.75, size=2).astype(np.float32)
        while np.linalg.norm(target - block) < 0.55:
            target = self.rng.uniform(-0.75, 0.75, size=2).astype(np.float32)
        robot = block + self.rng.normal(0.0, 0.28, size=2).astype(np.float32)
        robot = np.clip(robot, -0.95, 0.95)
        self.state_obj = PushState(robot=robot, block=block, target=target)
        self.initial_distance = max(float(np.linalg.norm(target - block)), 1e-6)
        return self.state()

    def state(self) -> np.ndarray:
        s = self.state_obj
        return np.concatenate([s.robot, s.block, s.target, s.target - s.block]).astype(np.float32)

    def progress(self) -> float:
        distance = float(np.linalg.norm(self.state_obj.target - self.state_obj.block))
        return float(np.clip(1.0 - distance / self.initial_distance, 0.0, 1.0))

    def is_success(self) -> bool:
        return float(np.linalg.norm(self.state_obj.target - self.state_obj.block)) <= self.goal_radius

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, float]]:
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        prev_progress = self.progress()
        delta = action * self.action_scale
        s = self.state_obj
        robot_next = np.clip(s.robot + delta, -1.0, 1.0)
        distance_to_block = float(np.linalg.norm(robot_next - s.block))
        block_next = s.block.copy()
        if distance_to_block <= self.contact_radius:
            contact_gain = 1.0 - distance_to_block / self.contact_radius
            block_next = block_next + self.push_strength * contact_gain * delta
            block_next = np.clip(block_next, -1.0, 1.0)
        self.state_obj = PushState(robot=robot_next, block=block_next, target=s.target)
        self.steps += 1
        progress = self.progress()
        success = self.is_success()
        done = success or self.steps >= self.max_steps
        reward = (progress - prev_progress) * 10.0 + (1.0 if success else 0.0)
        info = {
            "progress": progress,
            "success": float(success),
            "distance": float(np.linalg.norm(self.state_obj.target - self.state_obj.block)),
        }
        return self.state(), float(reward), bool(done), info

    def render(self, size: int = 128) -> np.ndarray:
        frame = np.full((size, size, 3), 255, dtype=np.uint8)

        def to_px(point: np.ndarray) -> tuple[int, int]:
            clipped = np.clip(point, -1.0, 1.0)
            x = int((clipped[0] + 1.0) * 0.5 * (size - 1))
            y = int((1.0 - (clipped[1] + 1.0) * 0.5) * (size - 1))
            return x, y

        def draw_disc(point: np.ndarray, radius: int, color: tuple[int, int, int]) -> None:
            cx, cy = to_px(point)
            yy, xx = np.ogrid[:size, :size]
            mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
            frame[mask] = np.array(color, dtype=np.uint8)

        draw_disc(self.state_obj.target, 8, (88, 180, 95))
        draw_disc(self.state_obj.block, 7, (66, 133, 244))
        draw_disc(self.state_obj.robot, 5, (234, 67, 53))
        return frame


def expert_action(state: np.ndarray, gain: float = 5.0) -> np.ndarray:
    robot = state[0:2]
    block = state[2:4]
    target = state[4:6]
    direction = target - block
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return np.zeros(2, dtype=np.float32)
    unit = direction / norm
    contact_point = block - unit * 0.14
    if np.linalg.norm(robot - contact_point) > 0.10:
        desired = contact_point - robot
    else:
        desired = unit
    return np.clip(desired * gain, -1.0, 1.0).astype(np.float32)

