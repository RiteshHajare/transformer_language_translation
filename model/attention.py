# model/attention.py

import numpy as np
import math


def softmax(x):
    """
    Numerically stable softmax along last axis.
    Subtracts max before exp to prevent overflow.

    x: any shape — softmax applied along axis=-1
    """
    # subtract max for numerical stability
    # keepdims=True so broadcasting works correctly
    x_max = np.max(x, axis=-1, keepdims=True)
    e_x   = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Core attention mechanism — the actual math.

    Args:
        Q    : (batch, num_heads, seq_q, d_k)
        K    : (batch, num_heads, seq_k, d_k)
        V    : (batch, num_heads, seq_k, d_v)
        mask : (batch, 1, 1, seq_k) or (batch, 1, seq_q, seq_k)
               True = block this position

    Returns:
        output  : (batch, num_heads, seq_q, d_v)
        weights : (batch, num_heads, seq_q, seq_k)  — for visualization
    """
    d_k = Q.shape[-1]

    # ── STEP 1: compute raw scores ──
    # Q · K^T  →  how much each query matches each key
    # Q:  (batch, heads, seq_q, d_k)
    # K^T:(batch, heads, d_k,   seq_k)   ← transpose last two dims
    # out:(batch, heads, seq_q, seq_k)
    scores = np.matmul(Q, K.transpose(0, 1, 3, 2))   # (B, H, seq_q, seq_k)

    # ── STEP 2: scale ──
    # without scaling, dot products grow large as d_k increases
    # large values push softmax into near-zero gradient regions
    # dividing by sqrt(d_k) keeps variance stable
    scores = scores / math.sqrt(d_k)                  # (B, H, seq_q, seq_k)

    # ── STEP 3: apply mask ──
    # masked positions get -1e9 so after softmax they become ~0
    # mask True = block this position
    if mask is not None:
        # mask: (batch, 1, 1, seq_k) broadcasts over heads and seq_q
        scores = np.where(mask, -1e9, scores)

    # ── STEP 4: softmax → attention weights ──
    # each row (query position) sums to 1.0
    weights = softmax(scores)                          # (B, H, seq_q, seq_k)

    # ── STEP 5: weighted sum of values ──
    # weights:(B, H, seq_q, seq_k)
    # V:      (B, H, seq_k, d_v)
    # output: (B, H, seq_q, d_v)
    output = np.matmul(weights, V)

    return output, weights


class MultiHeadAttention:
    """
    Multi-head attention from scratch.
    Used in three places in the transformer:
      1. Encoder self-attention        (Q=K=V=encoder input)
      2. Decoder masked self-attention (Q=K=V=decoder input, causal mask)
      3. Decoder cross-attention       (Q=decoder, K=V=encoder output)
    """

    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k       = d_model // num_heads   # dimension per head
        self.d_v       = d_model // num_heads

        # ── weight matrices ──
        # In the paper each head has its own WQ, WK, WV
        # In practice we use one big matrix and split — same math, faster
        # shape: (d_model, d_model) = (256, 256)
        scale = 1.0 / math.sqrt(d_model)
        self.WQ = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.WK = np.random.randn(d_model, d_model).astype(np.float32) * scale
        self.WV = np.random.randn(d_model, d_model).astype(np.float32) * scale

        # output projection — mixes information across heads
        # shape: (d_model, d_model)
        self.WO = np.random.randn(d_model, d_model).astype(np.float32) * scale

    def split_heads(self, x):
        """
        Reshape from (batch, seq, d_model)
                  to (batch, num_heads, seq, d_k)
        so each head gets its own slice of dimensions.

        Example with d_model=256, num_heads=8, d_k=32:
          (4, 10, 256) → (4, 10, 8, 32) → (4, 8, 10, 32)
        """
        batch, seq, d_model = x.shape
        # reshape: split last dim into (num_heads, d_k)
        x = x.reshape(batch, seq, self.num_heads, self.d_k)
        # transpose: move heads dim before seq dim
        # (batch, seq, heads, d_k) → (batch, heads, seq, d_k)
        return x.transpose(0, 2, 1, 3)

    def combine_heads(self, x):
        """
        Reverse of split_heads.
        (batch, num_heads, seq, d_k) → (batch, seq, d_model)

        Example:
          (4, 8, 10, 32) → (4, 10, 8, 32) → (4, 10, 256)
        """
        batch, heads, seq, d_k = x.shape
        # move heads back after seq
        x = x.transpose(0, 2, 1, 3)
        # merge heads and d_k back into d_model
        return x.reshape(batch, seq, self.d_model)

    def forward(self, Q_in, K_in, V_in, mask=None):
        """
        Args:
            Q_in  : (batch, seq_q, d_model)  — query source
            K_in  : (batch, seq_k, d_model)  — key source
            V_in  : (batch, seq_k, d_model)  — value source
            mask  : (batch, 1, 1, seq_k) or (batch, 1, seq_q, seq_k)
                    True = block this position

        For encoder self-attention:   Q_in = K_in = V_in = encoder_emb
        For decoder self-attention:   Q_in = K_in = V_in = decoder_emb
        For decoder cross-attention:  Q_in = decoder_emb,
                                      K_in = V_in = encoder_output

        Returns:
            output  : (batch, seq_q, d_model)
            weights : (batch, num_heads, seq_q, seq_k)
        """
        # ── STEP 1: linear projections ──
        # project input into Q, K, V spaces
        # (batch, seq, d_model) · (d_model, d_model) → (batch, seq, d_model)
        Q = np.matmul(Q_in, self.WQ)   # (batch, seq_q, d_model)
        K = np.matmul(K_in, self.WK)   # (batch, seq_k, d_model)
        V = np.matmul(V_in, self.WV)   # (batch, seq_k, d_model)

        # ── STEP 2: split into heads ──
        # (batch, seq, d_model) → (batch, num_heads, seq, d_k)
        Q = self.split_heads(Q)        # (batch, heads, seq_q, d_k)
        K = self.split_heads(K)        # (batch, heads, seq_k, d_k)
        V = self.split_heads(V)        # (batch, heads, seq_k, d_v)

        # ── STEP 3: scaled dot product attention ──
        # all heads computed simultaneously via batch matmul
        # (batch, heads, seq_q, d_k) × (batch, heads, d_k, seq_k)
        attn_out, weights = scaled_dot_product_attention(Q, K, V, mask)
        # attn_out: (batch, heads, seq_q, d_v)
        # weights:  (batch, heads, seq_q, seq_k)

        # ── STEP 4: combine heads ──
        # (batch, heads, seq_q, d_v) → (batch, seq_q, d_model)
        concat = self.combine_heads(attn_out)

        # ── STEP 5: output projection ──
        # (batch, seq_q, d_model) · (d_model, d_model) → (batch, seq_q, d_model)
        output = np.matmul(concat, self.WO)

        return output, weights