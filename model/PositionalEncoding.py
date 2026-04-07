# model/PositionalEncoding.py

import numpy as np
import math


class PositionalEncoding:
    """
    Adds sinusoidal position information to token embeddings.
    No learnable parameters — pure math, built once at __init__.

    Backward: gradient passes straight through the addition (PE is constant),
    then through the dropout mask that was applied during forward.
    """

    def __init__(self, d_model, max_seq_len, dropout=0.1):
        self.d_model = d_model
        self.dropout = dropout

        # build PE matrix once — shape (1, max_seq_len, d_model)
        pe       = np.zeros((max_seq_len, d_model), dtype=np.float32)
        position = np.arange(0, max_seq_len).reshape(-1, 1).astype(np.float32)
        div_term = np.exp(
            np.arange(0, d_model, 2).astype(np.float32)
            * (-math.log(10000.0) / d_model)
        )
        angles        = position * div_term   # (max_seq_len, d_model/2)
        pe[:, 0::2]   = np.sin(angles)
        pe[:, 1::2]   = np.cos(angles)
        self.pe       = pe[np.newaxis, :, :]  # (1, max_seq_len, d_model)

        self._cache = {}

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, training=True):
        """
        x       : (B, S, d_model) — token embeddings
        Returns : (B, S, d_model)
        """
        B, S, _ = x.shape
        pe_slice = self.pe[:, :S, :]           # (1, S, d_model)
        z        = x + pe_slice                # (B, S, d_model)

        dropout_mask = None
        if training and self.dropout > 0.0:
            keep         = 1.0 - self.dropout
            dropout_mask = np.random.binomial(1, keep, size=z.shape).astype(np.float32)
            z            = z * dropout_mask / keep

        self._cache = {'dropout_mask': dropout_mask}
        return z

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_out):
        """
        d_out  : (B, S, d_model) — upstream gradient

        Returns gradient w.r.t. the embedding input x.
        PE adds a constant so its gradient is zero (no params to update).
        """
        mask = self._cache['dropout_mask']
        if mask is not None:
            keep  = 1.0 - self.dropout
            d_out = d_out * mask / keep

        # addition: gradient passes through to x unchanged
        return d_out   # (B, S, d_model)