"""P x K identity batch sampler. Use as a batch_sampler:

    sampler = PKBatchSampler(dataset.labels, p=16, k=4, seed=0)   # batch = 16 ids x 4 images = 64
    sampler.set_epoch(epoch)                                      # call every epoch; same (seed, epoch) -> same batches
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=...)

Each batch: P distinct identities (drawn without replacement from a fresh permutation, reshuffled when exhausted) and K
images of each, without replacement; an identity with fewer than K images is sampled with replacement. An epoch has
`batches_per_epoch` batches (default len(labels) // (P*K), about one pass over the images).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


class PKBatchSampler:
    def __init__(self, labels, p: int, k: int, seed: int = 0, batches_per_epoch: int | None = None):
        self.index = defaultdict(list)
        for i, label in enumerate(labels):
            self.index[int(label)].append(i)
        self.ids = sorted(self.index)
        if p < 1 or k < 1:
            raise ValueError("p and k must be >= 1")
        if len(self.ids) < p:
            raise ValueError(f"need at least P={p} identities, the dataset has {len(self.ids)}")
        self.p, self.k, self.seed, self.epoch = p, k, seed, 0
        self.batches = batches_per_epoch if batches_per_epoch is not None else max(1, len(labels) // (p * k))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        queue: list[int] = []
        for _ in range(self.batches):
            while len(queue) < self.p:  # refill: whole permutations, so an id is never twice in one batch
                perm = [int(i) for i in rng.permutation(self.ids) if int(i) not in queue]
                queue += perm
            chosen, queue = queue[: self.p], queue[self.p:]
            batch = []
            for pid in chosen:
                pool = self.index[pid]
                batch += [int(i) for i in rng.choice(pool, size=self.k, replace=len(pool) < self.k)]
            yield batch
