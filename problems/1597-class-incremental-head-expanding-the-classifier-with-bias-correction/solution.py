import numpy as np


def _stable_softmax_ce(logits, y):
    """Mean softmax cross-entropy over rows of logits against integer targets y."""
    logits = np.asarray(logits, dtype=float)
    y = np.asarray(y, dtype=int)
    n = logits.shape[0]

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_sum_exp

    return float(np.mean(-log_probs[np.arange(n), y]))


def expand_head(W, b, n_new):
    """Expand classifier weights (d, C) and biases (C,) with `n_new` zero-initialized columns."""
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)
    d, C = W.shape

    W_new = np.zeros((d, C + n_new), dtype=float)
    W_new[:, :C] = W

    b_new = np.zeros((C + n_new,), dtype=float)
    b_new[:C] = b

    return W_new, b_new


def bic_apply(logits, n_old, alpha, beta):
    """Return a copy of logits with new-class columns (from `n_old` onward) scaled by alpha and shifted by beta."""
    out = np.array(logits, dtype=float, copy=True)
    out[:, n_old:] = alpha * out[:, n_old:] + beta
    return out


def bic_fit(logits_val, y_val, n_old, alphas, betas):
    """Grid search over (alpha, beta); returns (alpha, beta, loss) of the first minimum."""
    best_alpha = None
    best_beta = None
    best_loss = float("inf")

    for alpha in alphas:
        for beta in betas:
            corrected = bic_apply(logits_val, n_old, alpha, beta)
            loss = _stable_softmax_ce(corrected, y_val)
            if loss < best_loss:
                best_loss = loss
                best_alpha = alpha
                best_beta = beta

    return best_alpha, best_beta, round(best_loss, 6)


def new_class_prediction_rate(logits, n_old):
    """Fraction of rows whose argmax lies in the new classes (index >= n_old)."""
    logits = np.asarray(logits, dtype=float)
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds >= n_old))