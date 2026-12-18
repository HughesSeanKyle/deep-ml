import numpy as np


def task_vector(theta_ft, theta_pre):
    theta_ft = np.asarray(theta_ft, dtype=float)
    theta_pre = np.asarray(theta_pre, dtype=float)
    return theta_ft - theta_pre


def task_arithmetic(theta_pre, taus, lam):
    theta_pre = np.asarray(theta_pre, dtype=float)
    if len(taus) == 0:
        return theta_pre.copy()
    tau_sum = np.sum([np.asarray(t, dtype=float) for t in taus], axis=0)
    return theta_pre + lam * tau_sum


def ties_merge(theta_pre, taus, k_frac, lam=1.0):
    """Trim (top k_frac by magnitude), elect sign, disjoint mean; return theta_pre + lam * merged."""
    theta_pre = np.asarray(theta_pre, dtype=float)
    P = theta_pre.shape[0]
    if len(taus) == 0:
        return theta_pre.copy()

    k = max(1, int(round(k_frac * P)))

    # 1. Trim: keep top-k entries by |tau| per task vector, zero the rest
    trimmed = np.zeros((len(taus), P), dtype=float)
    for i, tau in enumerate(taus):
        tau_arr = np.asarray(tau, dtype=float)
        top_idx = np.argsort(-np.abs(tau_arr), kind="stable")[:k]
        trimmed[i, top_idx] = tau_arr[top_idx]

    # 2. Elect Sign: sign of the sum across trimmed vectors (+1 when sum == 0)
    col_sums = np.sum(trimmed, axis=0)
    elected_sign = np.where(col_sums >= 0.0, 1.0, -1.0)

    # 3. Disjoint Merge: average non-zero entries whose sign matches elected_sign
    agree_mask = (trimmed != 0.0) & (np.sign(trimmed) == elected_sign)
    agree_counts = np.sum(agree_mask, axis=0)
    agree_sums = np.sum(np.where(agree_mask, trimmed, 0.0), axis=0)

    merged = np.divide(
        agree_sums,
        agree_counts,
        out=np.zeros(P, dtype=float),
        where=agree_counts > 0,
    )

    return theta_pre + lam * merged


def merge_report(theta_pre, taus, k_frac, decimals=4):
    """{"plain_mean": task arithmetic with lam = 1/len(taus), "ties": ties_merge with lam = 1}, rounded lists."""
    plain = task_arithmetic(theta_pre, taus, lam=1.0 / len(taus))
    ties = ties_merge(theta_pre, taus, k_frac=k_frac, lam=1.0)
    return {
        "plain_mean": [round(float(x), decimals) for x in plain],
        "ties": [round(float(x), decimals) for x in ties],
    }