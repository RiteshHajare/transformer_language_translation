# model/embedding.py  (GPU-aware)

import math
import numpy as np
from backend import xp, to_gpu


class Embedding:
    """
    Embedding table lives on GPU.
    Backward uses xp.scatter_add (CuPy) / np.add.at (NumPy) — same call.
    """
    def __init__(self, vocab_size, d_model, learning_rate=0.01):
        self.vocab_size    = vocab_size
        self.d_model       = d_model
        self.learning_rate = learning_rate
        self._scale        = math.sqrt(d_model)

        mat = np.random.randn(vocab_size, d_model).astype(np.float32) * (1.0 / self._scale)
        mat[0] = 0.0   # PAD row
        self.embedding_matrix  = to_gpu(mat)
        self.dembedding_matrix = xp.zeros_like(self.embedding_matrix)

    def forward(self, batch_indices):
        """batch_indices: GPU int32 (B, S)  →  (B, S, d_model)"""
        return self.embedding_matrix[batch_indices] * self._scale

    def backward(self, batch_indices, doutput):
        """
        batch_indices : GPU int32  (B, S)
        doutput       : GPU float32 (B, S, d_model)
        """
        scaled = doutput * self._scale
        d = xp.zeros_like(self.embedding_matrix)
        # works for both numpy (add.at) and cupy (scatter_add / add.at)
        xp.add.at(d, batch_indices, scaled)
        self.dembedding_matrix = d

    def optimise(self):
        """Simple SGD fallback — prefer Adam via train.py."""
        xp.clip(self.dembedding_matrix, -1, 1, out=self.dembedding_matrix)
        self.embedding_matrix -= self.learning_rate * self.dembedding_matrix