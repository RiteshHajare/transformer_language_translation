# model/encoder_layer.py

import numpy as np
from model.attention    import MultiHeadAttention
from model.add_norm     import AddAndNorm
from model.feed_forward import FeedForward


class EncoderLayer:
    """
    One complete encoder layer (stacked N times).

    Forward flow:
      x_in
      → self_attn(Q=K=V=x_in)   → dropout  → Add&Norm  → x1
      → ffn(x1)                              → Add&Norm  → x_out

    Backward is the exact reverse.
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.self_attn   = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1  = AddAndNorm(d_model)
        self.ffn         = FeedForward(d_model, d_ff, dropout)
        self.add_norm_2  = AddAndNorm(d_model)
        self.dropout_rate = dropout
        self._cache      = {}

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, src_mask, training=True):
        """
        x        : (B, S, d_model)
        src_mask : (B, 1, 1, S)  — True where PAD
        Returns  : (B, S, d_model)
        """
        x_in = x

        # ── sublayer 1: self-attention ──
        attn_raw, _ = self.self_attn.forward(
            Q_in=x_in, K_in=x_in, V_in=x_in, mask=src_mask
        )   # (B, S, d_model)

        # dropout on attention output (store mask for backward)
        attn_dropout_mask = None
        if training and self.dropout_rate > 0.0:
            keep              = 1.0 - self.dropout_rate
            attn_dropout_mask = np.random.binomial(1, keep, attn_raw.shape).astype(np.float32)
            attn_raw          = attn_raw * attn_dropout_mask / keep

        x1 = self.add_norm_1.forward(x_in, attn_raw)   # (B, S, d_model)

        # ── sublayer 2: feed-forward ──
        ffn_out = self.ffn.forward(x1, training)        # (B, S, d_model)
        x_out   = self.add_norm_2.forward(x1, ffn_out)  # (B, S, d_model)

        self._cache = {
            'x_in':             x_in,
            'attn_dropout_mask': attn_dropout_mask,
            'training':         training,
        }

        return x_out

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_out):
        """
        d_out : (B, S, d_model) — upstream gradient from next layer

        Returns gradient w.r.t. the layer input x_in.
        Weight gradients are stored inside each sublayer's ._grads dict.
        """
        c = self._cache

        # ── Add&Norm 2 backward ──
        # forward: x_out = add_norm_2(x1, ffn_out)
        d_x1_from_residual, d_ffn_out = self.add_norm_2.backward(d_out)

        # ── FFN backward ──
        d_x1_from_ffn = self.ffn.backward(d_ffn_out)   # (B, S, d_model)

        # combine gradients for x1
        d_x1 = d_x1_from_residual + d_x1_from_ffn      # (B, S, d_model)

        # ── Add&Norm 1 backward ──
        # forward: x1 = add_norm_1(x_in, attn_raw_after_dropout)
        d_x_in_from_residual, d_attn_dropped = self.add_norm_1.backward(d_x1)

        # ── attention dropout backward ──
        mask = c['attn_dropout_mask']
        if mask is not None:
            keep        = 1.0 - self.dropout_rate
            d_attn_raw  = d_attn_dropped * mask / keep
        else:
            d_attn_raw  = d_attn_dropped

        # ── self-attention backward ──
        # Q_in = K_in = V_in = x_in → sum all three input gradients
        d_Q, d_K, d_V = self.self_attn.backward(d_attn_raw)
        d_x_in_from_attn = d_Q + d_K + d_V             # (B, S, d_model)

        # total gradient for x_in
        d_x_in = d_x_in_from_residual + d_x_in_from_attn

        return d_x_in


class Encoder:
    """Full encoder: stack of N EncoderLayers."""

    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        self.layers = [
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]

    def forward(self, x, src_mask, training=True):
        for layer in self.layers:
            x = layer.forward(x, src_mask, training)
        return x

    def backward(self, d_out):
        """
        d_out : gradient w.r.t. encoder final output (from decoder cross-attention)

        Propagates backward through all layers in reverse.
        Returns gradient w.r.t. encoder input (embedding + PE output).
        """
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
        return d_out