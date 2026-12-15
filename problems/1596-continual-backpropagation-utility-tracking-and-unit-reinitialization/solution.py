import numpy as np


def update_utility(u, h, W_out, eta):
    u = np.asarray(u, dtype=float)
    h = np.asarray(h, dtype=float)
    W_out = np.asarray(W_out, dtype=float)

    mean_act = np.mean(np.abs(h), axis=0)
    out_weight_sum = np.sum(np.abs(W_out), axis=1)
    instantaneous = mean_act * out_weight_sum

    return eta * u + (1.0 - eta) * instantaneous


def select_replacements(u, age, maturity, n_replace):
    u = np.asarray(u, dtype=float)
    age = np.asarray(age)

    if n_replace <= 0:
        return []

    eligible_idx = np.flatnonzero(age >= maturity)
    if eligible_idx.size == 0:
        return []

    # Sort eligible units by ascending utility, breaking ties by lower original index
    order = np.argsort(u[eligible_idx], kind="stable")
    chosen = eligible_idx[order[:n_replace]]
    return sorted(int(i) for i in chosen)


def reinit_units(W_in, W_out, idx, rng, scale):
    """Return (W_in_new, W_out_new) with redrawn incoming columns and zeroed outgoing rows for idx."""
    W_in_new = np.array(W_in, dtype=float, copy=True)
    W_out_new = np.array(W_out, dtype=float, copy=True)
    d = W_in_new.shape[0]

    for j in idx:
        W_in_new[:, j] = rng.normal(0.0, scale, size=d)
        W_out_new[j, :] = 0.0

    return W_in_new, W_out_new


def cbp_step(state, h, rng, eta, rho, maturity, scale):
    """One continual-backprop maintenance step on {"W_in", "W_out", "u", "age", "acc"}; returns a new state."""
    W_in = np.array(state["W_in"], dtype=float, copy=True)
    W_out = np.array(state["W_out"], dtype=float, copy=True)
    u = np.array(state["u"], dtype=float, copy=True)
    age = np.array(state["age"], copy=True)
    acc = float(state["acc"])

    U = W_in.shape[1]

    # 1. Update utility and increment ages
    u = update_utility(u, h, W_out, eta)
    age = age + 1

    # 2. Accumulate fractional replacement budget
    acc += rho * U
    n_replace = int(acc)
    acc -= n_replace

    # 3. Select, reinitialize, and reset stats for replaced units
    idx = select_replacements(u, age, maturity, n_replace)
    if len(idx) > 0:
        W_in, W_out = reinit_units(W_in, W_out, idx, rng, scale)
        u[idx] = 0.0
        age[idx] = 0

    return {
        "W_in": W_in,
        "W_out": W_out,
        "u": u,
        "age": age,
        "acc": acc,
    }