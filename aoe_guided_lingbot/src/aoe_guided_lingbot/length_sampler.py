"""Form stackable native batches without padding action or video tensors."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class LengthBucketSampler(Sampler[int]):
    """Batch same-length episodes and give every rank the same number of updates.

    Complete the last batch in each bucket by repeating shuffled examples from
    that bucket. Only whole batches are repeated for distributed alignment.
    """

    def __init__(
        self, lengths: Sequence[int], batch_size: int, num_replicas: int,
        rank: int, accumulation_steps: int, seed: int = 42,
    ):
        if not lengths or min(batch_size, num_replicas, accumulation_steps, min(lengths)) < 1:
            raise ValueError("Expected positive training sizes and at least one latent sequence")
        if not 0 <= rank < num_replicas:
            raise ValueError("Invalid distributed rank")
        self.epoch = 0
        self.seed = seed
        self.rank = rank
        self.num_replicas = num_replicas
        self.batch_size = batch_size
        self.groups = defaultdict(list)
        for index, length in enumerate(lengths):
            self.groups[length].append(index)
        block_size = num_replicas * accumulation_steps
        batches = sum(math.ceil(len(group) / batch_size) for group in self.groups.values())
        self.total_batches = math.ceil(batches / block_size) * block_size

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for group in self.groups.values():
            indices = group.copy()
            rng.shuffle(indices)
            padding = -len(indices) % self.batch_size
            indices += (indices * math.ceil(padding / len(indices)))[:padding]
            for start in range(0, len(indices), self.batch_size):
                batches.append(indices[start : start + self.batch_size])
        rng.shuffle(batches)
        batches = (batches * math.ceil(self.total_batches / len(batches)))[: self.total_batches]
        for batch in batches[self.rank :: self.num_replicas]:
            yield from batch

    def __len__(self) -> int:
        return self.total_batches // self.num_replicas * self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
