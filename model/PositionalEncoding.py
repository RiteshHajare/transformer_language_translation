# model/positional_encoding.py

import numpy as np
import math

class PositionalEncoding:
    """
    Adds position information to token embeddings.
    Built once at __init__, reused for every batch.
    No learnable parameters — pure math.
    """

    def __init__(self, d_model, max_seq_len, dropout=0.1):
        self.d_model  = d_model
        self.dropout  = dropout

        # ── build PE matrix once ──
        # shape: (max_seq_len, d_model)
        pe = np.zeros((max_seq_len, d_model), dtype=np.float32)

        # column vector of positions [0, 1, 2, ..., max_seq_len-1]
        # shape: (max_seq_len, 1)
        position = np.arange(0, max_seq_len).reshape(-1, 1).astype(np.float32)

        # frequency divisors — one per dimension pair
        # shape: (d_model/2,)
        div_term = np.exp(
            np.arange(0, d_model, 2).astype(np.float32)
            * (-math.log(10000.0) / d_model)
        )

        # position * div_term → (max_seq_len, d_model/2)
        # each row i = [pos_i/10000^0, pos_i/10000^(2/d), ...]
        angles = position * div_term   # (max_seq_len, d_model/2)

        pe[:, 0::2] = np.sin(angles)   # even dimensions
        pe[:, 1::2] = np.cos(angles)   # odd  dimensions

        # add batch dimension → (1, max_seq_len, d_model)
        # the 1 will broadcast over batch_size later
        self.pe = pe[np.newaxis, :, :]  # (1, max_seq_len, d_model)

    def forward(self, x, training=True):
        """
        Args:
            x       : numpy array (batch_size, seq_len, d_model)
                      output of TokenEmbedding.forward()
            training: if True, apply dropout

        Returns:
            numpy array (batch_size, seq_len, d_model)
            same shape as input — position info added in
        """
        batch_size, seq_len, d_model = x.shape

        # slice PE to actual seq_len of this batch
        # self.pe shape: (1, max_seq_len, d_model)
        # sliced:        (1, seq_len,     d_model)
        # x shape:       (batch_size, seq_len, d_model)
        # numpy broadcasts (1, seq_len, d_model) across batch automatically
        pe_slice = self.pe[:batch_size, :seq_len, :]   # (1, seq_len, d_model)

        # add position info into embeddings
        x = x + pe_slice                     # (batch_size, seq_len, d_model)

        # dropout — randomly zero some values during training
        # prevents over-reliance on specific position patterns
        if training and self.dropout > 0.0:
            mask = np.random.binomial(
                n=1,
                p=1.0 - self.dropout,
                size=x.shape
            ).astype(np.float32)
            # scale up surviving values so expected sum stays same
            x = x * mask / (1.0 - self.dropout)

        return x   # (batch_size, seq_len, d_model)