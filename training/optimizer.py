# training/optimizer.py

import numpy as np


class AdamOptimizer:
    """
    Adam optimizer from scratch.
    Paper uses Adam with β1=0.9, β2=0.98, ε=1e-9.
    
    Adam keeps a running estimate of:
      m = first moment  (mean of gradients)
      v = second moment (mean of squared gradients)
    
    These make updates adaptive per parameter —
    parameters with large gradients get smaller updates.
    """

    def __init__(self, beta1=0.9, beta2=0.98, eps=1e-9):
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self.t     = 0          # timestep counter

        # moment estimates stored per parameter array
        # key = id of numpy array, value = (m, v)
        self.m = {}
        self.v = {}

    def update(self, param, grad, lr):
        """
        Update a single parameter array in-place.

        Args:
            param : numpy array — weight matrix to update
            grad  : numpy array — gradient, same shape as param
            lr    : float       — current learning rate from scheduler
        """
        self.t += 1
        pid = id(param)

        # initialize moments to zero on first update
        if pid not in self.m:
            self.m[pid] = np.zeros_like(param)
            self.v[pid] = np.zeros_like(param)

        # update biased moment estimates
        self.m[pid] = self.beta1 * self.m[pid] + (1 - self.beta1) * grad
        self.v[pid] = self.beta2 * self.v[pid] + (1 - self.beta2) * (grad ** 2)

        # bias correction — moments are biased toward 0 at start
        m_hat = self.m[pid] / (1 - self.beta1 ** self.t)
        v_hat = self.v[pid] / (1 - self.beta2 ** self.t)

        # parameter update
        param -= lr * m_hat / (np.sqrt(v_hat) + self.eps)