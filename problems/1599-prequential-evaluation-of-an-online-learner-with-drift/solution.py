import math
import numpy as np


def online_logreg_step(w, x, y, lr):
    """Predict with sigmoid(w . x), then take one log-loss gradient step. Returns (pred, w_next)."""
    z = float(np.dot(w, x))
    p = 1.0 / (1.0 + math.exp(-z))
    pred = int(p >= 0.5)
    w_next = w - lr * (p - y) * x
    return pred, w_next


def prequential(X, y, w0, lr, window):
    """{"accuracy", "windows", "w"} from a test-then-train pass over the stream."""
    w = np.array(w0, dtype=float, copy=True)
    n = len(X)
    correct = []

    for i in range(n):
        pred, w = online_logreg_step(w, X[i], y[i], lr)
        correct.append(int(pred == y[i]))

    accuracy = float(np.mean(correct)) if n > 0 else 0.0
    windows = [
        float(np.mean(correct[start : start + window]))
        for start in range(0, n, window)
    ]

    return {
        "accuracy": accuracy,
        "windows": windows,
        "w": [round(float(val), 4) for val in w],
    }


def make_drift_stream(n, d, drift_at, rng):
    """Generate (n, d) standard normal features with a label flip at index `drift_at`."""
    X = rng.normal(size=(n, d))
    y = np.empty(n, dtype=int)
    y[:drift_at] = (X[:drift_at, 0] > 0).astype(int)
    y[drift_at:] = (X[drift_at:, 0] <= 0).astype(int)
    return X, y


def recovery_steps(window_acc, window, drift_at, threshold):
    """Examples from `drift_at` to the end of the first post-drift window meeting `threshold`."""
    first_win_idx = math.ceil(drift_at / window)
    for win_idx in range(first_win_idx, len(window_acc)):
        if window_acc[win_idx] >= threshold:
            window_end = (win_idx + 1) * window
            return int(window_end - drift_at)
    return -1