import numpy as np

class ReplayBuffer:
    """
    A fixed-size circular buffer to store and sample experience tuples
    for off-policy reinforcement learning.
    """
    def __init__(self, capacity: int):
        """Initialize buffer with given maximum capacity."""
        self.capacity = capacity
        self.buffer = [None] * capacity
        self.pos = 0
        self.count = 0

    def add(self, state, action, reward, next_state, done):
        """Store a transition in the buffer."""
        transition = (
            np.asarray(state),
            action,
            reward,
            np.asarray(next_state),
            done,
        )
        self.buffer[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity
        if self.count < self.capacity:
            self.count += 1

    def sample(self, batch_size: int, seed: int = None) -> dict:
        """
        Randomly sample a batch of transitions without replacement.
        Returns dict with keys: 'states', 'actions', 'rewards', 'next_states', 'dones'.
        """
        if batch_size > self.count:
            raise ValueError(f"Cannot sample {batch_size} transitions from buffer of size {self.count}.")

        rng = np.random.RandomState(seed) if seed is not None else np.random
        indices = rng.choice(self.count, size=batch_size, replace=False)

        states, actions, rewards, next_states, dones = zip(*(self.buffer[i] for i in indices))

        return {
            "states": np.stack(states),
            "actions": np.array(actions),
            "rewards": np.array(rewards),
            "next_states": np.stack(next_states),
            "dones": np.array(dones),
        }

    def size(self) -> int:
        """Return current number of stored transitions."""
        return self.count