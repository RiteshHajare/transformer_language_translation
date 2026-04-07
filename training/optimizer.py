# training/optimizer.py

import numpy as np


class AdamOptimizer:
    """
    Adam optimizer from scratch.
    Paper uses Adam with β1=0.9, β2=0.98, ε=1e-9.

    FIX vs original: self.t is now per-parameter (keyed by id).
    The original had a single shared counter incremented on every .update()
    call, which caused badly over-corrected bias estimates when many parameters
    are updated per step.
    """

    def __init__(self, beta1=0.9, beta2=0.98, eps=1e-9):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps

        # keyed by id(param) — one set of moments and one timestep per array
        self.m = {}
        self.v = {}
        self.t = {}   # per-parameter step counter

    def update(self, param, grad, lr):
        """
        Update a single parameter array in-place.

        Args:
            param : numpy array — weight matrix to update
            grad  : numpy array — gradient, same shape as param
            lr    : float       — current learning rate from scheduler
        """
        pid = id(param)

        # initialise moments and step counter on first visit
        if pid not in self.m:
            self.m[pid] = np.zeros_like(param)
            self.v[pid] = np.zeros_like(param)
            self.t[pid] = 0

        self.t[pid] += 1
        t = self.t[pid]

        # update biased first and second moment estimates
        self.m[pid] = self.beta1 * self.m[pid] + (1 - self.beta1) * grad
        self.v[pid] = self.beta2 * self.v[pid] + (1 - self.beta2) * (grad ** 2)

        # bias-corrected estimates
        m_hat = self.m[pid] / (1 - self.beta1 ** t)
        v_hat = self.v[pid] / (1 - self.beta2 ** t)

        # in-place parameter update
        param -= lr * m_hat / (np.sqrt(v_hat) + self.eps)