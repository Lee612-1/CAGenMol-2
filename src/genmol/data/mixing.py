"""Weighted-mix iterable over two sub-datasets.

Used to interleave the mol-only and pocket-mol-score streams during training.
The mixing weights are typically derived from dataset sizes by temperature:

    p_i  =  N_i ** alpha  /  sum_j(N_j ** alpha)

alpha=0.5 gives a ~3:1 ratio when one dataset is 10x larger than the other —
the smaller (pocket) set is over-represented relative to its raw frequency,
which avoids gradient starvation on the score head.
"""

import random
from typing import Sequence

import torch


class WeightedMixedIterable(torch.utils.data.IterableDataset):
    """Yield from one of `datasets` per draw, probability = `weights[i]`.

    When a sub-iterator exhausts, it's automatically restarted (one full pass
    per source = one epoch of that source; the mixed stream never ends).
    """

    def __init__(self, datasets: Sequence[torch.utils.data.IterableDataset],
                 weights: Sequence[float], seed: int = 7):
        super().__init__()
        assert len(datasets) == len(weights), "datasets and weights length mismatch"
        assert all(w >= 0 for w in weights), "weights must be non-negative"
        s = sum(weights)
        assert s > 0, "weights must not all be zero"
        self.datasets = list(datasets)
        self.weights = [w / s for w in weights]
        self.seed = int(seed)

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        wid = worker.id if worker is not None else 0
        rng = random.Random(self.seed + wid * 9973)
        iters = [iter(d) for d in self.datasets]
        while True:
            i = rng.choices(range(len(iters)), self.weights)[0]
            row = None
            for _ in range(2):
                try:
                    row = next(iters[i])
                except StopIteration:
                    iters[i] = iter(self.datasets[i])
                    continue
                if row is not None:
                    break
            if row is None:
                continue
            yield row


def temperature_weights(sizes: Sequence[float], alpha: float = 0.5):
    sizes = [max(float(s), 1.0) for s in sizes]
    raw = [s ** alpha for s in sizes]
    z = sum(raw)
    return [w / z for w in raw]
