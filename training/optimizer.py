# training/optimizer.py  (GPU-aware)

from backend import xp


class AdamOptimizer:
    """
    Adam — all moment tensors live on the same device as the params (GPU).
    Per-parameter step counter (fixes the shared-t bug from original).
    """
    def __init__(self, beta1=0.9, beta2=0.98, eps=1e-9):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self.m     = {}
        self.v     = {}
        self.t     = {}

    def update(self, param, grad, lr):
        pid = id(param)
        if pid not in self.m:
            self.m[pid] = xp.zeros_like(param)
            self.v[pid] = xp.zeros_like(param)
            self.t[pid] = 0

        self.t[pid] += 1
        t = self.t[pid]

        self.m[pid] = self.beta1 * self.m[pid] + (1 - self.beta1) * grad
        self.v[pid] = self.beta2 * self.v[pid] + (1 - self.beta2) * (grad ** 2)

        m_hat = self.m[pid] / (1 - self.beta1 ** t)
        v_hat = self.v[pid] / (1 - self.beta2 ** t)

        param -= lr * m_hat / (xp.sqrt(v_hat) + self.eps)