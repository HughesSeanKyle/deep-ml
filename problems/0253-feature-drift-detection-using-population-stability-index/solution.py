import numpy as np

def detect_feature_drift(reference_data: list, production_data: list, num_bins: int = 10) -> dict:
    """
    Detect feature drift using Population Stability Index (PSI).
    
    Args:
        reference_data: List of feature values from reference distribution (e.g., training)
        production_data: List of feature values from production distribution
        num_bins: Number of bins for histogram comparison
    
    Returns:
        dict with 'psi', 'drift_detected', and 'drift_level'
    """
    if len(reference_data) == 0 or len(production_data) == 0:
        return {}

    ref = np.asarray(reference_data, dtype=float)
    prod = np.asarray(production_data, dtype=float)

    global_min = min(ref.min(), prod.min())
    global_max = max(ref.max(), prod.max())

    if global_min == global_max:
        return {
            "psi": 0.0,
            "drift_detected": False,
            "drift_level": "none",
        }

    # num_bins equal-width bins: [e_j, e_{j+1}), with last bin [e_{k-1}, e_k]
    bin_edges = np.linspace(global_min, global_max, num_bins + 1)

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    prod_counts, _ = np.histogram(prod, bins=bin_edges)

    q = ref_counts / len(ref)
    p = prod_counts / len(prod)

    eps = 0.0001
    q = np.where(q == 0, eps, q)
    p = np.where(p == 0, eps, p)

    psi = float(np.sum((p - q) * np.log(p / q)))
    psi_rounded = round(psi, 4)

    if psi < 0.1:
        drift_level = "none"
    elif psi < 0.25:
        drift_level = "moderate"
    else:
        drift_level = "significant"

    return {
        "psi": psi_rounded,
        "drift_detected": bool(psi >= 0.1),
        "drift_level": drift_level,
    }