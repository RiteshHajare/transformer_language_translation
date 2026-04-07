# model/attention.py

import numpy as np
import math


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def softmax(x):
    """Numerically stable softmax along last axis."""
    x_max = np.max(x, axis=-1, keepdims=True)
    e_x   = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def _sdpa_forward(Q, K, V, mask=None):
    """
    Scaled dot-product attention — forward only.
    Returns output and attention weights (needed for backward).

    Q, K : (B, H, Sq/Sk, d_k)
    V    : (B, H, Sk, d_v)
    mask : True = block this position
    """
    d_k = Q.shape[-1]

    scores  = np.matmul(Q, K.transpose(0, 1, 3, 2)) / math.sqrt(d_k)  # (B,H,Sq,Sk)

    if mask is not None:
        scores = np.where(mask, -1e9, scores)

    weights = softmax(scores)                          # (B,H,Sq,Sk)
    output  = np.matmul(weights, V)                   # (B,H,Sq,d_v)

    return output, weights


def _sdpa_backward(d_output, Q_h, K_h, V_h, weights, mask=None):
    """
    Backward through scaled dot-product attention.

    d_output : (B,H,Sq,d_v)
    Returns  : d_Q, d_K, d_V — same shapes as Q_h, K_h, V_h
    """
    d_k = Q_h.shape[-1]

    # gradient w.r.t. V:  output = weights @ V
    d_V = np.matmul(weights.transpose(0, 1, 3, 2), d_output)  # (B,H,Sk,d_v)

    # gradient w.r.t. weights:  output = weights @ V
    d_weights = np.matmul(d_output, V_h.transpose(0, 1, 3, 2))  # (B,H,Sq,Sk)

    # softmax backward:  d_scores = w * (d_w - sum(d_w * w, axis=-1))
    d_scores = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True))

    # scale backward
    d_scores = d_scores / math.sqrt(d_k)

    # masked positions had score -1e9 → output ~0 → no gradient flows back
    if mask is not None:
        d_scores = np.where(mask, 0.0, d_scores)

    # gradient w.r.t. Q, K:  scores = Q @ K^T
    d_Q = np.matmul(d_scores,                   K_h)             # (B,H,Sq,d_k)
    d_K = np.matmul(d_scores.transpose(0,1,3,2), Q_h)            # (B,H,Sk,d_k)

    return d_Q, d_K, d_V


# ──────────────────────────────────────────────────────────────────────────────
# public forward wrapper (kept for external callers)
# ──────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(Q, K, V, mask=None):
    """Public API — same as before."""
    output, weights = _sdpa_forward(Q, K, V, mask)
    return output, weights


# ──────────────────────────────────────────────────────────────────────────────
# Multi-Head Attention
# ──────────────────────────────────────────────────────────────────────────────

class MultiHeadAttention:
    """
    Multi-head attention used in three roles:
      1. Encoder self-attention        (Q=K=V=encoder input)
      2. Decoder masked self-attention (Q=K=V=decoder input, causal mask)
      3. Decoder cross-attention       (Q=decoder, K=V=encoder output)
    """

    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k       = d_model // num_heads
        self.d_v       = d_model // num_heads

        scale    = 1.0 / math.sqrt(d_model)
        self.WQ  = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.WK  = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.WV  = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.WO  = np.random.randn(d_model, d_model).astype(np.float32) * scale

        self._cache = {}
        self._grads = {}

    # ------------------------------------------------------------------
    def split_heads(self, x):
        """(B, S, d_model) → (B, H, S, d_k)"""
        B, S, _ = x.shape
        return x.reshape(B, S, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

    def combine_heads(self, x):
        """(B, H, S, d_k) → (B, S, d_model)"""
        B, H, S, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, S, self.d_model)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, Q_in, K_in, V_in, mask=None):
        """
        Q_in, K_in, V_in : (B, seq, d_model)
        mask              : True = block  (broadcast-safe shape)
        Returns           : output (B, seq_q, d_model), weights
        """
        # linear projections
        Q = np.matmul(Q_in, self.WQ)   # (B, Sq, d_model)
        K = np.matmul(K_in, self.WK)   # (B, Sk, d_model)
        V = np.matmul(V_in, self.WV)   # (B, Sk, d_model)

        # split into heads
        Q_h = self.split_heads(Q)      # (B, H, Sq, d_k)
        K_h = self.split_heads(K)      # (B, H, Sk, d_k)
        V_h = self.split_heads(V)      # (B, H, Sk, d_v)

        # attention
        attn_out, weights = _sdpa_forward(Q_h, K_h, V_h, mask)
        # attn_out: (B,H,Sq,d_v)   weights: (B,H,Sq,Sk)

        # combine & project
        concat = self.combine_heads(attn_out)           # (B, Sq, d_model)
        output = np.matmul(concat, self.WO)             # (B, Sq, d_model)

        # cache everything needed for backward
        self._cache = {
            'Q_in': Q_in, 'K_in': K_in, 'V_in': V_in,
            'Q_h':  Q_h,  'K_h':  K_h,  'V_h':  V_h,
            'weights': weights,
            'concat':  concat,
            'mask':    mask,
        }

        return output, weights

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_output):
        """
        d_output : (B, Sq, d_model)  — upstream gradient

        Returns  : (d_Q_in, d_K_in, d_V_in)
                   gradients w.r.t. the three inputs to forward().
        Stores weight gradients in self._grads.
        """
        c = self._cache

        # ── output projection backward ──
        # output = concat @ WO
        d_WO     = np.einsum('bsi,bsj->ij', c['concat'], d_output)  # (d_model, d_model)
        d_concat = np.matmul(d_output, self.WO.T)                   # (B, Sq, d_model)

        # ── combine_heads backward = split_heads on gradient ──
        d_attn_out = self.split_heads(d_concat)                      # (B,H,Sq,d_v)

        # ── scaled dot-product attention backward ──
        d_Q_h, d_K_h, d_V_h = _sdpa_backward(
            d_attn_out,
            c['Q_h'], c['K_h'], c['V_h'],
            c['weights'], c['mask']
        )

        # ── split_heads backward = combine_heads on gradient ──
        d_Q = self.combine_heads(d_Q_h)   # (B, Sq, d_model)
        d_K = self.combine_heads(d_K_h)   # (B, Sk, d_model)
        d_V = self.combine_heads(d_V_h)   # (B, Sk, d_model)

        # ── linear projection backward ──
        d_WQ = np.einsum('bsi,bsj->ij', c['Q_in'], d_Q)  # (d_model, d_model)
        d_WK = np.einsum('bsi,bsj->ij', c['K_in'], d_K)
        d_WV = np.einsum('bsi,bsj->ij', c['V_in'], d_V)

        d_Q_in = np.matmul(d_Q, self.WQ.T)   # (B, Sq, d_model)
        d_K_in = np.matmul(d_K, self.WK.T)   # (B, Sk, d_model)
        d_V_in = np.matmul(d_V, self.WV.T)   # (B, Sk, d_model)

        self._grads = {'WQ': d_WQ, 'WK': d_WK, 'WV': d_WV, 'WO': d_WO}

        return d_Q_in, d_K_in, d_V_in