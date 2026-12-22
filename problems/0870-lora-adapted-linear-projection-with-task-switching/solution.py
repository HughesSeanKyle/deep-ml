import numpy as np

class LoRALinear:
    def __init__(self, W0: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float):
        """
        W0: frozen base weight, shape (d_out, d_in)
        A:  trainable low-rank factor, shape (r, d_in)
        B:  trainable low-rank factor, shape (d_out, r)
        alpha: scaling factor for the low-rank update
        """
        self.W0 = np.array(W0, dtype=float, copy=True)
        self.A = np.array(A, dtype=float, copy=True)
        self.B = np.array(B, dtype=float, copy=True)
        self.alpha = float(alpha)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=float)
        r = self.A.shape[0]
        scale = self.alpha / r
        return (self.W0 @ x_arr) + scale * (self.B @ (self.A @ x_arr))

    def num_trainable_params(self) -> int:
        return int(self.A.size + self.B.size)

    def merged_weight(self) -> np.ndarray:
        r = self.A.shape[0]
        scale = self.alpha / r
        return self.W0 + scale * (self.B @ self.A)

    def switch_task(self, A_new: np.ndarray, B_new: np.ndarray) -> None:
        self.A = np.array(A_new, dtype=float, copy=True)
        self.B = np.array(B_new, dtype=float, copy=True)