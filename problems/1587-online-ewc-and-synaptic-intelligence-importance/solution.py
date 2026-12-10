import numpy as np


def online_ewc_update(omega_prev, fisher_new, gamma):
    """Running importance: gamma * Omega_prev + F_new."""
    omega_prev = np.asarray(omega_prev, dtype=float)
    fisher_new = np.asarray(fisher_new, dtype=float)
    return gamma * omega_prev + fisher_new


def si_path_integral(grads, deltas):
    """(K, P) gradients and applied parameter changes -> (P,) omega = -sum_k g * delta."""
    grads = np.asarray(grads, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    return -np.sum(grads * deltas, axis=0)


def si_importance(omega, theta_start, theta_end, xi):
    """omega / ((theta_end - theta_start)^2 + xi), elementwise."""
    omega = np.asarray(omega, dtype=float)
    theta_start = np.asarray(theta_start, dtype=float)
    theta_end = np.asarray(theta_end, dtype=float)
    disp_sq = (theta_end - theta_start) ** 2
    return omega / (disp_sq + xi)


def accumulate_si(Omega_prev, omega, theta_start, theta_end, xi):
    """Omega_prev + si_importance(...)."""
    Omega_prev = np.asarray(Omega_prev, dtype=float)
    return Omega_prev + si_importance(omega, theta_start, theta_end, xi)