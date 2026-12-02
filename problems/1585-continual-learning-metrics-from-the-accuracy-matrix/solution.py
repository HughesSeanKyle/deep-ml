import numpy as np


def _raw_per_task_forgetting(R):
    """Unrounded per-task forgetting array of length T-1."""
    R = np.asarray(R, dtype=float)
    T = R.shape[0]
    if T <= 1:
        return np.array([], dtype=float)
    # Peak accuracy across rows 0..T-2 for tasks 0..T-2, minus final row T-1
    best_earlier = np.max(R[:-1, :-1], axis=0)
    final_acc = R[-1, :-1]
    return best_earlier - final_acc


def per_task_forgetting(R, decimals=4):
    """List of length T-1: best earlier accuracy minus final accuracy, per task."""
    diffs = _raw_per_task_forgetting(R)
    return [round(float(x), decimals) for x in diffs]


def cl_metrics(R, baseline, decimals=4):
    """ACC, BWT, FWT and forgetting from a (T, T) accuracy matrix (rows = after training task i)."""
    R = np.asarray(R, dtype=float)
    T = R.shape[0]
    b = np.broadcast_to(np.asarray(baseline, dtype=float), (T,))

    acc = float(np.mean(R[-1]))

    if T == 1:
        bwt = 0.0
        fwt = 0.0
        forgetting = 0.0
    else:
        # Backward transfer: final accuracy minus accuracy right after learning each task (0..T-2)
        bwt = float(np.mean(R[-1, :-1] - np.diag(R)[:-1]))
        # Forward transfer: superdiagonal R[j-1, j] minus baseline b[j] for j = 1..T-1
        fwt = float(np.mean(np.diag(R, k=1) - b[1:]))
        # Forgetting: mean of unrounded per-task forgetting
        forgetting = float(np.mean(_raw_per_task_forgetting(R)))

    return {
        "ACC": round(acc, decimals),
        "BWT": round(bwt, decimals),
        "FWT": round(fwt, decimals),
        "forgetting": round(forgetting, decimals),
    }
