import numpy as np


def softmax_ce(W, X, y):
    """Mean cross-entropy of logits X @ W and its gradient with respect to W."""
    n = X.shape[0]
    logits = X @ W
    # Log-sum-exp trick for numerical stability
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    # Mean cross-entropy loss
    correct_log_probs = -np.log(probs[np.arange(n), y])
    loss = float(np.mean(correct_log_probs))

    # Gradient w.r.t. logits: (probs - onehot) / n
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n

    # Chain rule through logits = X @ W
    grad = X.T @ dlogits
    return loss, grad


def replay_step(W, X_new, y_new, X_buf, y_buf, rho, lr):
    """One GD step on (1 - rho) * L_new + rho * L_buf. Returns (W_next, info)."""
    loss_new, grad_new = softmax_ce(W, X_new, y_new)

    if rho == 0.0 or X_buf.shape[0] == 0:
        loss_buf = 0.0
        grad_buf = np.zeros_like(W)
    else:
        loss_buf, grad_buf = softmax_ce(W, X_buf, y_buf)

    objective = (1.0 - rho) * loss_new + rho * loss_buf
    grad_total = (1.0 - rho) * grad_new + rho * grad_buf

    W_next = W - lr * grad_total
    info = {
        "loss_new": round(float(loss_new), 6),
        "loss_buf": round(float(loss_buf), 6),
        "objective": round(float(objective), 6),
    }
    return W_next, info


def forgetting_curve(W0, X_new, y_new, X_buf, y_buf, X_old_test, y_old_test, rhos, steps, lr, decimals=4):
    """Old-task test cross-entropy after `steps` replay steps, one value per rho."""
    results = []
    for rho in rhos:
        W = np.array(W0, dtype=float, copy=True)
        for _ in range(steps):
            W, _ = replay_step(W, X_new, y_new, X_buf, y_buf, rho, lr)
        test_loss, _ = softmax_ce(W, X_old_test, y_old_test)
        results.append(round(float(test_loss), decimals))
    return results
