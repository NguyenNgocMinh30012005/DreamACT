from __future__ import annotations

import torch

from dreamact.candidates import GaussianCandidateGenerator
from dreamact.data import ChunkDataset, build_chunk_arrays, generate_episodes
from dreamact.models import MLPChunkPolicy, ProgressWorldModel
from dreamact.reranker import WorldModelReranker


def test_dataset_shapes() -> None:
    arrays = build_chunk_arrays(generate_episodes(3, seed=3, max_steps=12), chunk_len=3)
    dataset = ChunkDataset(arrays)
    sample = dataset[0]
    assert sample["state"].shape == (8,)
    assert sample["action_chunk"].shape == (3, 2)
    assert len(dataset) > 0


def test_policy_and_world_model_forward() -> None:
    policy = MLPChunkPolicy(chunk_len=3)
    world_model = ProgressWorldModel(chunk_len=3)
    state = torch.zeros(4, 8)
    chunk = policy(state)
    output = world_model(state, chunk)
    assert chunk.shape == (4, 3, 2)
    assert output["progress"].shape == (4,)
    assert torch.all(output["risk"] >= 0.0)


def test_reranker_selects_candidate() -> None:
    model = ProgressWorldModel(chunk_len=3)
    generator = GaussianCandidateGenerator(num_candidates=4, sigma=0.1)
    reranker = WorldModelReranker(model, generator)
    selected, details = reranker.select(torch.zeros(8), torch.zeros(3, 2))
    assert selected.shape == (3, 2)
    assert details["scores"].shape == (4,)

