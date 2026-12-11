import numpy as np


def agem_project(g, g_ref):
    """Project g to be orthogonal to g_ref when g . g_ref < 0; otherwise return g."""
    g = np.asarray(g, dtype=float)
    g_ref = np.asarray(g_ref, dtype=float)

    denom = float(np.dot(g_ref, g_ref))
    if denom == 0.0:
        return g.copy()

    dot = float(np.dot(g, g_ref))
    if dot >= 0.0:
        return g.copy()

    return g - (dot / denom) * g_ref


def gem_violations(g, G_ref, tol=0.0):
    """Sorted indices k with g . G_ref[k] < -tol."""
    g = np.asarray(g, dtype=float)
    G_ref = np.asarray(G_ref, dtype=float)
    if G_ref.size == 0:
        return []

    dots = G_ref @ g
    return [int(k) for k in np.where(dots < -tol)[0]]


def agem_sequence(g_list, g_ref_list, lr, theta0, decimals=4):
    """Apply projected gradient steps; return (theta as rounded list, number of projected steps)."""
    theta = np.array(theta0, dtype=float, copy=True)
    n_projected = 0

    for g, g_ref in zip(g_list, g_ref_list):
        g_arr = np.asarray(g, dtype=float)
        g_ref_arr = np.asarray(g_ref, dtype=float)

        denom = float(np.dot(g_ref_arr, g_ref_arr))
        dot = float(np.dot(g_arr, g_ref_arr))

        if denom > 0.0 and dot < 0.0:
            step_g = g_arr - (dot / denom) * g_ref_arr
            n_projected += 1
        else:
            step_g = g_arr

        theta -= lr * step_g

    return [round(float(val), decimals) for val in theta], n_projected