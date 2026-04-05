# model/add_norm.py

import numpy as np


class LayerNorm:
    """
    Normalizes each token's vector independently across d_model dimensions.
    Has two learnable parameters: gamma (scale) and beta (shift).
    Initialized as gamma=1, beta=0 → identity transform at start of training.
    """

    def __init__(self, d_model, eps=1e-6):
        self.eps   = eps
        self.d_model = d_model

        # learnable parameters — same shape as one token vector
        # gamma=1 means "don't scale yet", beta=0 means "don't shift yet"
        # model learns to adjust these during training
        self.gamma = np.ones(d_model,  dtype=np.float32)  # (d_model,)
        self.beta  = np.zeros(d_model, dtype=np.float32)  # (d_model,)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            (batch, seq_len, d_model) — same shape, normalized
        """
        # compute mean and std across d_model dimension (axis=-1)
        # keepdims=True so shapes broadcast correctly
        mean = np.mean(x, axis=-1, keepdims=True)   # (batch, seq, 1)
        std  = np.std( x, axis=-1, keepdims=True)   # (batch, seq, 1)

        # normalize — each token vector becomes mean=0, std=1
        x_norm = (x - mean) / (std + self.eps)      # (batch, seq, d_model)

        # scale and shift with learned parameters
        # gamma, beta shape (d_model,) broadcasts over (batch, seq, d_model)
        return self.gamma * x_norm + self.beta       # (batch, seq, d_model)


class AddAndNorm:
    """
    Wraps LayerNorm with the residual (skip) connection.
    Applied after EVERY sublayer (attention or FFN).
    output = LayerNorm(x + Sublayer(x))
    """

    def __init__(self, d_model):
        self.norm = LayerNorm(d_model)

    def forward(self, x, sublayer_output):
        """
        Args:
            x               : (batch, seq, d_model) — original input BEFORE sublayer
            sublayer_output : (batch, seq, d_model) — output of attention or FFN

        Returns:
            (batch, seq, d_model)
        """
        # add original input to sublayer output (residual connection)
        # then normalize the result
        return self.norm.forward(x + sublayer_output)