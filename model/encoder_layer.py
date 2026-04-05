# model/encoder_layer.py

import numpy as np
from model.attention    import MultiHeadAttention
from model.add_norm     import AddAndNorm
from model.feed_forward import FeedForward


class EncoderLayer:
    """
    One complete encoder layer. Stacked N=3 times to form the full encoder.

    Flow:
      x → [Multi-Head Self-Attention] → Add&Norm → [FFN] → Add&Norm → output
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        # sublayer 1: self-attention
        self.self_attn   = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1  = AddAndNorm(d_model)

        # sublayer 2: feed-forward
        self.ffn         = FeedForward(d_model, d_ff, dropout)
        self.add_norm_2  = AddAndNorm(d_model)

        self.dropout_rate = dropout

    def forward(self, x, src_mask, training=True):
        """
        Args:
            x        : (batch, seq_len, d_model) — input embeddings or prev layer output
            src_mask : (batch, 1, 1, seq_len)    — True where PAD
            training : bool

        Returns:
            (batch, seq_len, d_model)
        """
        # ── sublayer 1: self-attention ──
        # Q=K=V=x because encoder attends to itself
        attn_out, _ = self.self_attn.forward(
            Q_in = x,
            K_in = x,
            V_in = x,
            mask = src_mask
        )
        # dropout on sublayer output before adding residual
        if training and self.dropout_rate > 0.0:
            keep = 1.0 - self.dropout_rate
            mask = np.random.binomial(1, keep, attn_out.shape).astype(np.float32)
            attn_out = attn_out * mask / keep

        # residual + normalize
        # x = original input before attention (the skip connection)
        x = self.add_norm_1.forward(x, attn_out)   # (batch, seq, d_model)

        # ── sublayer 2: feed-forward ──
        ffn_out = self.ffn.forward(x, training)

        # residual + normalize
        # x here = output of add_norm_1 (skip over FFN)
        x = self.add_norm_2.forward(x, ffn_out)    # (batch, seq, d_model)

        return x


class Encoder:
    """
    Full encoder = stack of N EncoderLayers.
    """

    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        self.layers = [
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]

    def forward(self, x, src_mask, training=True):
        """
        Args:
            x        : (batch, src_seq_len, d_model) — after embedding + PE
            src_mask : (batch, 1, 1, src_seq_len)

        Returns:
            (batch, src_seq_len, d_model) — encoder output (K,V for decoder)
        """
        # pass through each layer sequentially
        # output of layer N becomes input of layer N+1
        for layer in self.layers:
            x = layer.forward(x, src_mask, training)
        return x