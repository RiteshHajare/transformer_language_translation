# model/encoder_layer.py  (GPU-aware)

from backend import xp
from model.attention    import MultiHeadAttention
from model.add_norm     import AddAndNorm
from model.feed_forward import FeedForward


class EncoderLayer:
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.self_attn    = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1   = AddAndNorm(d_model)
        self.ffn          = FeedForward(d_model, d_ff, dropout)
        self.add_norm_2   = AddAndNorm(d_model)
        self.dropout_rate = dropout
        self._cache       = {}

    def forward(self, x, src_mask, training=True):
        x_in = x

        attn_raw, _ = self.self_attn.forward(
            Q_in=x_in, K_in=x_in, V_in=x_in, mask=src_mask
        )

        attn_dmask = None
        if training and self.dropout_rate > 0.0:
            keep       = 1.0 - self.dropout_rate
            attn_dmask = xp.random.binomial(
                1, keep, attn_raw.shape
            ).astype(xp.float32)
            attn_raw   = attn_raw * attn_dmask / keep

        x1    = self.add_norm_1.forward(x_in, attn_raw)
        ffn   = self.ffn.forward(x1, training)
        x_out = self.add_norm_2.forward(x1, ffn)

        self._cache = {'x_in': x_in, 'attn_dmask': attn_dmask}
        return x_out

    def backward(self, d_out):
        c = self._cache

        d_x1_res, d_ffn   = self.add_norm_2.backward(d_out)
        d_x1_ffn          = self.ffn.backward(d_ffn)
        d_x1              = d_x1_res + d_x1_ffn

        d_xin_res, d_attn_drop = self.add_norm_1.backward(d_x1)
        if c['attn_dmask'] is not None:
            d_attn_drop = d_attn_drop * c['attn_dmask'] / (1.0 - self.dropout_rate)

        d_Q, d_K, d_V     = self.self_attn.backward(d_attn_drop)
        d_xin_attn        = d_Q + d_K + d_V
        return d_xin_res + d_xin_attn


class Encoder:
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
        for layer in reversed(self.layers):
            d_out = layer.backward(d_out)
        return d_out