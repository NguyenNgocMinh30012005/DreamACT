from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def save_gif(frames: list[np.ndarray], path: str | Path, fps: int = 12) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, duration=1.0 / fps)

