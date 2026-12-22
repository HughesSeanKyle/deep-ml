import numpy as np

def lora_task_switch(W0: np.ndarray, adapters: list, task_sequence: list, x: np.ndarray, scaling: float = 1.0) -> np.ndarray:
    """
    Apply a sequence of LoRA-adapted linear transformations to x, switching
    adapters according to task_sequence while keeping W0 frozen.

    Args:
        W0: Base frozen weight matrix of shape (d_out, d_in).
        adapters: List of (A, B) tuples; A has shape (r, d_in), B has shape (d_out, r).
        task_sequence: List of indices into `adapters` indicating which task to use.
        x: Input batch of shape (batch, d_in).
        scaling: Scalar multiplier applied to the low-rank update.

    Returns:
        numpy array of shape (len(task_sequence), batch, d_out) with stacked outputs.
    """
    W0 = np.asarray(W0, dtype=float)
    x = np.asarray(x, dtype=float)

    if len(task_sequence) == 0:
        return np.empty((0, x.shape[0], W0.shape[0]), dtype=float)

    # Precompute base projection once since W0 never changes across tasks
    base_out = x @ W0.T

    # Cache unique task outputs so repeated indices in task_sequence reuse work
    cache = {}
    outputs = []
    for t in task_sequence:
        if t not in cache:
            A, B = adapters[t]
            A = np.asarray(A, dtype=float)
            B = np.asarray(B, dtype=float)
            # Low-rank bottleneck path: x @ A.T -> (batch, r), then @ B.T -> (batch, d_out)
            lora_out = scaling * ((x @ A.T) @ B.T)
            cache[t] = base_out + lora_out
        outputs.append(cache[t])

    return np.stack(outputs, axis=0)