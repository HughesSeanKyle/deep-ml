import numpy as np


def packnet_prune(W, free_mask, prune_frac):
    """Prune the smallest-magnitude free weights. Returns (task_mask, new_free_mask, W_pruned)."""
    W = np.asarray(W, dtype=float)
    free_mask = np.asarray(free_mask, dtype=bool)
    P = W.shape[0]

    free_idx = np.flatnonzero(free_mask)
    n_free = free_idx.size
    n_prune = int(prune_frac * n_free)

    # Sort free indices by ascending |W|, breaking ties by lower original index
    order = np.argsort(np.abs(W[free_idx]), kind="stable")
    pruned_global_idx = free_idx[order[:n_prune]]
    kept_global_idx = free_idx[order[n_prune:]]

    task_mask = np.zeros(P, dtype=bool)
    task_mask[kept_global_idx] = True

    new_free_mask = np.zeros(P, dtype=bool)
    new_free_mask[pruned_global_idx] = True

    W_pruned = W.copy()
    W_pruned[pruned_global_idx] = 0.0

    return task_mask, new_free_mask, W_pruned


def packnet_inference_mask(task_masks, task_id):
    """Union of the masks of tasks 0..task_id."""
    return np.logical_or.reduce(task_masks[: task_id + 1])


def packnet_train_grad(grad, free_mask):
    """Gradient restricted to the free weights."""
    grad = np.asarray(grad, dtype=float)
    free_mask = np.asarray(free_mask, dtype=bool)
    return np.where(free_mask, grad, 0.0)


def capacity_schedule(P, prune_frac, n_tasks):
    """Weights owned by each successive task when each prunes prune_frac of what it was given."""
    owned = []
    n_free = int(P)
    for _ in range(n_tasks):
        n_prune = int(prune_frac * n_free)
        n_keep = n_free - n_prune
        owned.append(n_keep)
        n_free = n_prune
    return owned