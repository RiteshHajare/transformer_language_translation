# model/feed_forward.py

import numpy as np


def relu(x):
    """ReLU — max(0, x) elementwise."""
    return np.maximum(0, x)


class FeedForward:
    """
    Position-wise feed-forward network.
    Linear(d_model→d_ff) → ReLU → Dropout → Linear(d_ff→d_model)
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        self.d_model  = d_model
        self.d_ff     = d_ff
        self.dropout  = dropout

        scale1 = np.sqrt(2.0 / d_model)   # He init for ReLU
        scale2 = np.sqrt(2.0 / d_ff)

        self.W1 = np.random.randn(d_model, d_ff  ).astype(np.float32) * scale1
        self.b1 = np.zeros(d_ff,   dtype=np.float32)

        self.W2 = np.random.randn(d_ff,   d_model).astype(np.float32) * scale2
        self.b2 = np.zeros(d_model, dtype=np.float32)

        self._cache = {}
        self._grads = {}

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, training=True):
        """
        x        : (B, S, d_model)
        Returns  : (B, S, d_model)
        """
        # layer 1: expand
        out1 = np.matmul(x, self.W1) + self.b1   # (B, S, d_ff)

        # ReLU
        relu_out = relu(out1)                      # (B, S, d_ff)

        # dropout
        dropout_mask = None
        if training and self.dropout > 0.0:
            keep      = 1.0 - self.dropout
            dropout_mask = np.random.binomial(1, keep, size=relu_out.shape).astype(np.float32)
            relu_out  = relu_out * dropout_mask / keep

        # layer 2: compress
        out = np.matmul(relu_out, self.W2) + self.b2  # (B, S, d_model)

        # cache for backward
        self._cache = {
            'x':            x,
            'out1':         out1,
            'relu_out':     relu_out,
            'dropout_mask': dropout_mask,
        }

        return out

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_out):
        """
        d_out : (B, S, d_model)  — upstream gradient

        Returns gradient w.r.t. x.
        Stores weight gradients in self._grads.
        """
        c = self._cache

        # ── layer 2 backward:  out = relu_out @ W2 + b2 ──
        d_W2      = np.einsum('bsi,bsj->ij', c['relu_out'], d_out)  # (d_ff, d_model)
        d_b2      = d_out.sum(axis=(0, 1))                           # (d_model,)
        d_relu_out = np.matmul(d_out, self.W2.T)                    # (B, S, d_ff)

        # ── dropout backward ──
        if c['dropout_mask'] is not None:
            keep       = 1.0 - self.dropout
            d_relu_out = d_relu_out * c['dropout_mask'] / keep

        # ── ReLU backward: gate by (pre-activation > 0) ──
        d_out1 = d_relu_out * (c['out1'] > 0)                       # (B, S, d_ff)

        # ── layer 1 backward:  out1 = x @ W1 + b1 ──
        d_W1 = np.einsum('bsi,bsj->ij', c['x'], d_out1)             # (d_model, d_ff)
        d_b1 = d_out1.sum(axis=(0, 1))                              # (d_ff,)
        d_x  = np.matmul(d_out1, self.W1.T)                         # (B, S, d_model)

        self._grads = {'W1': d_W1, 'b1': d_b1, 'W2': d_W2, 'b2': d_b2}

        return d_x