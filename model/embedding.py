# model/embedding.py

import math
import numpy as np
import config


class Embedding:
    """
    Token embedding lookup table with sqrt(d_model) scaling.

    Forward : y = embedding_matrix[batch_indices] * sqrt(d_model)
    Backward: d_embedding_matrix[idx] += d_y * sqrt(d_model)
              (chain rule through the scaling factor)
    """

    def __init__(self, vocab_size, embedding_dim, learning_rate=0.01):
        self.vocab_size    = vocab_size
        self.embedding_dim = embedding_dim
        self.learning_rate = learning_rate   # kept for compatibility; use Adam in train.py

        self.embedding_matrix  = (
            np.random.randn(vocab_size, config.cfg.d_model)
            * (1.0 / math.sqrt(config.cfg.d_model))
        ).astype(np.float32)
        self.embedding_matrix[0] = 0.0        # PAD row stays zero

        self.dembedding_matrix = np.zeros_like(self.embedding_matrix)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, batch_indices):
        """
        batch_indices : (B, S) int array
        Returns       : (B, S, d_model)
        """
        embeddings = self.embedding_matrix[batch_indices]        # (B, S, d_model)
        return embeddings * math.sqrt(config.cfg.d_model)

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, batch_indices, doutput):
        """
        batch_indices : (B, S)          — token ids used in forward
        doutput       : (B, S, d_model) — upstream gradient

        Accumulates gradients into self.dembedding_matrix.
        Uses np.add.at for correct scatter-add (handles repeated indices).
        """
        # account for the sqrt(d_model) scaling applied in forward
        scaled_doutput = doutput * math.sqrt(self.embedding_dim)

        d = np.zeros_like(self.embedding_matrix)
        np.add.at(d, batch_indices, scaled_doutput)
        self.dembedding_matrix = d

    # ------------------------------------------------------------------
    # SGD update (kept for compatibility; prefer Adam in train.py)
    # ------------------------------------------------------------------
    def optimise(self):
        np.clip(self.dembedding_matrix, -1, 1, out=self.dembedding_matrix)
        self.embedding_matrix -= self.learning_rate * self.dembedding_matrix