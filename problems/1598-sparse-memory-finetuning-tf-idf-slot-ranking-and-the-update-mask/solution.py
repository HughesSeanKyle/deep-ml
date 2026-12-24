import numpy as np

def access_counts(topk_indices, n_slots):
    """Count total accesses per slot across an (n_tokens, k) index array."""
    topk = np.asarray(topk_indices, dtype=int)
    if topk.size == 0:
        return np.zeros(n_slots, dtype=int)
    return np.bincount(topk.ravel(), minlength=n_slots)

def slot_tfidf(tf, df, n_background):
    """Compute tf_s * ln(n_bg / (df_s + 1)) for each memory slot."""
    tf_arr = np.asarray(tf, dtype=float)
    df_arr = np.asarray(df, dtype=float)
    idf = np.log(float(n_background) / (df_arr + 1.0))
    return tf_arr * idf

def sparse_update_mask(scores, t):
    """Boolean mask marking up to `t` highest-scoring slots with strictly positive scores."""
    scores_arr = np.asarray(scores, dtype=float)
    n_slots = scores_arr.shape[0]
    mask = np.zeros(n_slots, dtype=bool)

    if t <= 0:
        return mask

    # Stable sort descending by score (ties broken by lower original index first)
    ranked = np.argsort(-scores_arr, kind="stable")
    chosen = [idx for idx in ranked[:t] if scores_arr[idx] > 0.0]
    mask[chosen] = True
    return mask

def apply_sparse_update(values, grads, mask, lr):
    """Return a copy of `values` updated by -lr * grads only on rows where `mask` is True."""
    out = np.array(values, dtype=float, copy=True)
    grads_arr = np.asarray(grads, dtype=float)
    mask_arr = np.asarray(mask, dtype=bool)
    out[mask_arr] -= lr * grads_arr[mask_arr]
    return out

def interference_rate(background_topk, mask):
    """Fraction of background tokens that retrieve at least one slot marked in `mask`."""
    bg = np.asarray(background_topk, dtype=int)
    if bg.size == 0:
        return 0.0
    mask_arr = np.asarray(mask, dtype=bool)
    # mask_arr[bg] has shape (n_tokens, k); check if any retrieved slot per token is True
    hit_per_token = np.any(mask_arr[bg], axis=1)
    return float(np.mean(hit_per_token))