from collections import deque
import numpy as np


class ReservoirBuffer:
    def __init__(self, capacity, seed=0):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.n_seen = 0
        self._items = []

    def add(self, x, y):
        self.n_seen += 1
        if self.capacity <= 0:
            return

        if len(self._items) < self.capacity:
            self._items.append((x, y))
        else:
            j = int(self.rng.integers(0, self.n_seen))
            if j < self.capacity:
                self._items[j] = (x, y)

    def items(self):
        """List of stored (x, y) pairs in slot order."""
        return list(self._items)

    def labels(self):
        return [y for _, y in self._items]

    def __len__(self):
        return len(self._items)


class ClassBalancedRing:
    def __init__(self, capacity, n_classes):
        self.capacity = capacity
        self.n_classes = n_classes
        self.per_class = capacity // n_classes
        self.n_seen = 0
        self._buckets = [deque(maxlen=self.per_class) for _ in range(n_classes)]

    def add(self, x, y):
        self.n_seen += 1
        if self.per_class > 0:
            self._buckets[y].append((x, y))

    def items(self):
        """Stored (x, y) pairs: class order, then oldest to newest within a class."""
        return [pair for bucket in self._buckets for pair in bucket]

    def labels(self):
        return [y for _, y in self.items()]

    def __len__(self):
        return sum(len(bucket) for bucket in self._buckets)


def sample_batch(buffer, k, rng):
    """k stored (x, y) pairs drawn without replacement over buffer.items() slot indices."""
    stored = buffer.items()
    indices = rng.choice(len(stored), size=k, replace=False)
    return [stored[int(i)] for i in indices]