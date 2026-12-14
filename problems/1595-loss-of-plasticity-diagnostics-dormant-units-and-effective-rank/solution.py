import numpy as np


def dormant_ratio(H, tau):
    """(fraction of dormant units, sorted dormant indices) using scores relative to the layer mean."""
    H = np.asarray(H, dtype=float)
    unit_means = np.mean(np.abs(H), axis=0)
    layer_mean = float(np.mean(unit_means))

    if layer_mean == 0.0:
        scores = np.zeros_like(unit_means)
    else:
        scores = unit_means / layer_mean

    dormant_indices = [int(i) for i in np.flatnonzero(scores <= tau)]
    ratio = float(len(dormant_indices) / H.shape[1])
    return ratio, dormant_indices


def effective_rank(H, eps=1e-12):
    """exp(entropy of normalised singular values) of the column-centred activations."""
    H = np.asarray(H, dtype=float)
    Hc = H - np.mean(H, axis=0, keepdims=True)
    singular_values = np.linalg.svd(Hc, compute_uv=False)

    valid = singular_values[singular_values >= eps]
    if valid.size == 0:
        return 0.0

    p = valid / np.sum(valid)
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def plasticity_report(H, W, tau, decimals=4):
    """Compute dormant ratio, effective rank, and Frobenius weight norm rounded to `decimals`."""
    W = np.asarray(W, dtype=float)
    ratio, _ = dormant_ratio(H, tau)
    eff_rank = effective_rank(H)
    weight_norm = float(np.linalg.norm(W))

    return {
        "dormant_ratio": round(ratio, decimals),
        "effective_rank": round(eff_rank, decimals),
        "weight_norm": round(weight_norm, decimals),
    }