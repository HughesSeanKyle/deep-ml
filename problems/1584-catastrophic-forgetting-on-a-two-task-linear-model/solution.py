import numpy as np


def ridge_fit(X, y, lam):
    """Closed-form ridge regression weights (no intercept)."""
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b)


def sequential_forgetting(XA, yA, XB, yB, lam=0.0, decimals=4):
    """
    Fit on A, fit on B, fit on A+B jointly. Report task-A and task-B MSEs and the forgetting
    mse_A_after_B - mse_A_after_A. All values rounded to `decimals`, as Python floats.
    """
    wA = ridge_fit(XA, yA, lam)
    wB = ridge_fit(XB, yB, lam)

    XJ = np.vstack([XA, XB])
    yJ = np.concatenate([yA, yB])
    wJ = ridge_fit(XJ, yJ, lam)

    def mse(X, y, w):
        return np.mean((X @ w - y) ** 2)

    mse_A_after_A = mse(XA, yA, wA)
    mse_A_after_B = mse(XA, yA, wB)
    mse_B_after_B = mse(XB, yB, wB)
    mse_A_joint = mse(XA, yA, wJ)
    mse_B_joint = mse(XB, yB, wJ)

    forgetting = mse_A_after_B - mse_A_after_A
    joint_total = mse_A_joint + mse_B_joint

    metrics = {
        "mse_A_after_A": mse_A_after_A,
        "mse_A_after_B": mse_A_after_B,
        "mse_B_after_B": mse_B_after_B,
        "mse_A_joint": mse_A_joint,
        "mse_B_joint": mse_B_joint,
        "forgetting": forgetting,
        "joint_total": joint_total,
    }

    return {k: round(float(v), decimals) for k, v in metrics.items()}
