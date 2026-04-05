# model/feed_forward.py

import numpy as np


def relu(x):
    """ReLU from scratch — max(0, x) elementwise."""
    return np.maximum(0, x)


class FeedForward:
    """
    Position-wise feed-forward network.
    Applied identically to EACH token independently.
    Two linear layers with ReLU + dropout between them.

    Architecture:
      Linear(d_model → d_ff)  →  ReLU  →  Dropout  →  Linear(d_ff → d_model)

    In the paper: d_model=512, d_ff=2048 (4x expansion)
    Your config:  d_model=256, d_ff=512  (2x expansion, fits 6GB GPU)
    """

    def __init__(self, d_model, d_ff, dropout=0.1):
        self.d_model = d_model
        self.d_ff    = d_ff
        self.dropout = dropout

        # weight matrices for two linear layers
        # using He initialization (good for ReLU networks)
        scale1 = np.sqrt(2.0 / d_model)   # He init for layer 1
        scale2 = np.sqrt(2.0 / d_ff)      # He init for layer 2

        # layer 1: expand d_model → d_ff
        self.W1 = np.random.randn(d_model, d_ff).astype(np.float32) * scale1
        self.b1 = np.zeros(d_ff, dtype=np.float32)

        # layer 2: compress d_ff → d_model
        self.W2 = np.random.randn(d_ff, d_model).astype(np.float32) * scale2
        self.b2 = np.zeros(d_model, dtype=np.float32)

    def forward(self, x, training=True):
        """
        Args:
            x        : (batch, seq_len, d_model)
            training : apply dropout only during training

        Returns:
            (batch, seq_len, d_model) — same shape as input
        """
        # ── layer 1: expand ──
        # (batch, seq, d_model) · (d_model, d_ff) → (batch, seq, d_ff)
        out = np.matmul(x, self.W1) + self.b1   # (batch, seq, d_ff)

        # ── ReLU activation ──
        out = relu(out)                           # (batch, seq, d_ff)

        # ── dropout between layers ──
        if training and self.dropout > 0.0:
            keep_prob = 1.0 - self.dropout
            mask = np.random.binomial(1, keep_prob, size=out.shape).astype(np.float32)
            out  = out * mask / keep_prob         # (batch, seq, d_ff)

        # ── layer 2: compress back ──
        # (batch, seq, d_ff) · (d_ff, d_model) → (batch, seq, d_model)
        out = np.matmul(out, self.W2) + self.b2  # (batch, seq, d_model)

        return out