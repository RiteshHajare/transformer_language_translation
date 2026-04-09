# model/PositionalEncoding.py  (GPU-aware)

import math
import numpy as np
from backend import xp, to_gpu


class PositionalEncoding:
    """
    PE matrix is built in NumPy then moved to GPU once — zero runtime cost.
    """
    def __init__(self, d_model, max_seq_len, dropout=0.1):
        self.d_model = d_model
        self.dropout = dropout

        pe       = np.zeros((max_seq_len, d_model), dtype=np.float32)
        position = np.arange(0, max_seq_len).reshape(-1, 1).astype(np.float32)
        div_term = np.exp(
            np.arange(0, d_model, 2).astype(np.float32)
            * (-math.log(10000.0) / d_model)
        )
        angles        = position * div_term
        pe[:, 0::2]   = np.sin(angles)
        pe[:, 1::2]   = np.cos(angles)

        # move to GPU once; (1, max_seq_len, d_model)
        self.pe      = to_gpu(pe[np.newaxis, :, :])
        self._cache  = {}

    def forward(self, x, training=True):
        B, S, _ = x.shape
        z        = x + self.pe[:, :S, :]

        dropout_mask = None
        if training and self.dropout > 0.0:
            keep         = 1.0 - self.dropout
            dropout_mask = xp.random.binomial(
                1, keep, size=z.shape
            ).astype(xp.float32)
            z = z * dropout_mask / keep

        self._cache = {'dropout_mask': dropout_mask}
        return z

    def backward(self, d_out):
        mask = self._cache['dropout_mask']
        if mask is not None:
            d_out = d_out * mask / (1.0 - self.dropout)
        return d_out