# model/add_norm.py

import numpy as np


class LayerNorm:
    """
    Normalizes each token vector across d_model dimensions.
    Learnable gamma (scale) and beta (shift), both shape (d_model,).

    Backward implements the closed-form gradient through population-std norm:

        dx = (1 / (N * sigma)) * (N * dx_hat
                                   - sum(dx_hat)
                                   - x_hat * sum(dx_hat * x_hat))

    where sigma = std + eps  and  N = d_model.
    """

    def __init__(self, d_model, eps=1e-6):
        self.eps     = eps
        self.d_model = d_model

        self.gamma = np.ones(d_model,  dtype=np.float32)  # (d_model,)
        self.beta  = np.zeros(d_model, dtype=np.float32)  # (d_model,)

        self._cache = {}
        self._grads = {}

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x):
        """
        x   : (batch, seq_len, d_model)
        out : (batch, seq_len, d_model)
        """
        mean  = np.mean(x, axis=-1, keepdims=True)   # (B, S, 1)
        std   = np.std( x, axis=-1, keepdims=True)   # (B, S, 1)  — population std
        x_norm = (x - mean) / (std + self.eps)       # (B, S, D)

        # cache what backward needs
        self._cache = {'x_norm': x_norm, 'std': std}

        return self.gamma * x_norm + self.beta        # (B, S, D)

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_out):
        """
        d_out : (batch, seq_len, d_model)  — upstream gradient

        Returns gradient w.r.t. the input x  (same shape as x).
        Stores d_gamma, d_beta in self._grads.
        """
        x_norm = self._cache['x_norm']   # (B, S, D)
        std    = self._cache['std']      # (B, S, 1)
        N      = d_out.shape[-1]         # d_model

        # gradients for learnable params — sum over batch and sequence
        d_gamma = np.sum(d_out * x_norm, axis=(0, 1))  # (D,)
        d_beta  = np.sum(d_out,          axis=(0, 1))  # (D,)
        self._grads = {'gamma': d_gamma, 'beta': d_beta}

        # gradient through normalization
        d_x_norm = d_out * self.gamma                  # (B, S, D)

        d_x = (1.0 / (N * (std + self.eps))) * (
            N * d_x_norm
            - np.sum(d_x_norm,          axis=-1, keepdims=True)
            - x_norm * np.sum(d_x_norm * x_norm, axis=-1, keepdims=True)
        )   # (B, S, D)

        return d_x


class AddAndNorm:
    """
    Residual connection followed by layer normalisation.
    output = LayerNorm(x + sublayer_output)

    Backward: gradient flows back through LayerNorm into both
    the residual path (x) and the sublayer path equally.
    """

    def __init__(self, d_model):
        self.norm = LayerNorm(d_model)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, sublayer_output):
        """
        x               : (B, S, D) — input before sublayer (residual)
        sublayer_output : (B, S, D) — attention or FFN output
        Returns         : (B, S, D)
        """
        return self.norm.forward(x + sublayer_output)

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_out):
        """
        d_out : (B, S, D)  — upstream gradient

        Returns (d_x, d_sublayer_output).
        Both are the same array because the residual connection
        sends the same gradient to both branches.
        """
        d_sum = self.norm.backward(d_out)  # gradient w.r.t. (x + sublayer_output)
        return d_sum, d_sum                # d_x,  d_sublayer_output