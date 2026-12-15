"""Indexed v3 deterministic data schedule for paired A0/A3 experiments.

Sampler randomization and image transformations depend only on experiment
seed, epoch and virtual dataset index, *not* on the architecture, number of
model parameters, DataLoader worker count, or global Python/PyTorch RNG.
"""
import hashlib
import json
import random

import numpy as np
import torch
from torch.utils.data import Sampler


class EpochSeededRandomSampler(Sampler[int]):
    """Per-epoch, seed-controlled permutation of virtual training indices."""

    def __init__(self, data_source, seed: int):
        self.data_source = data_source
        self.seed = int(seed)
        self.epoch = 1

    def set_epoch(self, epoch: int):
        if int(epoch) < 1:
            raise ValueError("epoch must be >= 1")
        self.epoch = int(epoch)

    def indices_for_epoch(self, epoch: int):
        if int(epoch) < 1:
            raise ValueError("epoch must be >= 1")
        # Build a local generator every time: order is independent of model
        # random states, worker launch, and evaluation frequency.
        gen = torch.Generator().manual_seed(self.seed + 104729 * int(epoch))
        return torch.randperm(len(self.data_source), generator=gen).tolist()

    def __iter__(self):
        return iter(self.indices_for_epoch(self.epoch))

    def __len__(self):
        return len(self.data_source)


def seed_data_worker(worker_id):
    """Seed non-indexed RNG calls in worker libraries, for completeness."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def training_schedule_sha256(dataset, sampler, epochs: int) -> str:
    """Fingerprint full (epoch, sample-order, transform RNG seed) schedule.

    This verifies matched *randomness inputs*, not model equivalence or
    numerical equality of training. Identical across paired A0/A3 runs.
    """
    digest = hashlib.sha256()
    for epoch in range(1, int(epochs) + 1):
        for index in sampler.indices_for_epoch(epoch):
            value = (epoch, index, dataset.indexed_seed(index, epoch))
            digest.update(json.dumps(value, separators=(",", ":")).encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()
