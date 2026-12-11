import numpy as np


def _log_softmax(z, T=1.0):
    """Row-wise numerically stable log-softmax of z / T."""
    scaled = np.asarray(z, dtype=float) / T
    max_z = np.max(scaled, axis=1, keepdims=True)
    shifted = scaled - max_z
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - log_sum_exp


def softmax(z, T=1.0):
    """Row-wise stable softmax of z / T."""
    return np.exp(_log_softmax(z, T=T))


def distillation_loss(old_logits_recorded, old_logits_current, T=2.0):
    """T^2 * mean cross-entropy between softened recorded targets and softened current predictions."""
    p_rec = softmax(old_logits_recorded, T=T)
    log_p_cur = _log_softmax(old_logits_current, T=T)
    ce_per_sample = -np.sum(p_rec * log_p_cur, axis=1)
    return float((T ** 2) * np.mean(ce_per_sample))


def lwf_loss(new_logits, labels, old_logits_recorded, old_logits_current, T=2.0, alpha=1.0, decimals=6):
    """Return {"ce", "distill", "total"} for the Learning-without-Forgetting objective."""
    new_logits = np.asarray(new_logits, dtype=float)
    labels = np.asarray(labels, dtype=int)
    n = new_logits.shape[0]

    log_probs_new = _log_softmax(new_logits, T=1.0)
    ce = float(np.mean(-log_probs_new[np.arange(n), labels]))
    distill = distillation_loss(old_logits_recorded, old_logits_current, T=T)
    total = ce + alpha * distill

    return {
        "ce": round(ce, decimals),
        "distill": round(distill, decimals),
        "total": round(total, decimals),
    }