import numpy as np


def diagonal_fisher(grads):
    """(N, P) per-sample log-likelihood gradients -> (P,) diagonal Fisher estimate."""
    grads = np.asarray(grads, dtype=float)
    return np.mean(grads ** 2, axis=0)


def ewc_penalty(theta, theta_star, fisher, lam):
    """Return (penalty, grad): lam/2 * sum F_i (theta_i - theta*_i)^2 and its gradient wrt theta."""
    theta = np.asarray(theta, dtype=float)
    theta_star = np.asarray(theta_star, dtype=float)
    fisher = np.asarray(fisher, dtype=float)

    diff = theta - theta_star
    penalty = 0.5 * lam * float(np.sum(fisher * (diff ** 2)))
    grad = lam * fisher * diff
    return penalty, grad


def ewc_quadratic_solution(h_B, theta_B, fisher, theta_star, lam):
    """Minimiser of sum_i 1/2 h_B_i (theta_i - theta_B_i)^2 + EWC penalty, coordinate-wise."""
    h_B = np.asarray(h_B, dtype=float)
    theta_B = np.asarray(theta_B, dtype=float)
    fisher = np.asarray(fisher, dtype=float)
    theta_star = np.asarray(theta_star, dtype=float)

    num = h_B * theta_B + lam * fisher * theta_star
    den = h_B + lam * fisher
    return num / den