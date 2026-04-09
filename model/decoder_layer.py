# model/decoder_layer.py  (GPU-aware)

import numpy as np
from backend import xp, to_gpu
from model.attention    import MultiHeadAttention
from model.add_norm     import AddAndNorm
from model.feed_forward import FeedForward


class DecoderLayer:
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.dropout_rate = dropout
        self.self_attn    = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1   = AddAndNorm(d_model)
        self.cross_attn   = MultiHeadAttention(d_model, num_heads)
        self.add_norm_2   = AddAndNorm(d_model)
        self.ffn          = FeedForward(d_model, d_ff, dropout)
        self.add_norm_3   = AddAndNorm(d_model)
        self._cache       = {}

    def _drop(self, x, training):
        if training and self.dropout_rate > 0.0:
            keep = 1.0 - self.dropout_rate
            m    = xp.random.binomial(1, keep, x.shape).astype(xp.float32)
            return x * m / keep, m
        return x, None

    def _drop_back(self, d, m):
        if m is not None:
            return d * m / (1.0 - self.dropout_rate)
        return d

    def forward(self, x, enc_output, src_mask, tgt_mask, training=True):
        x_in = x

        self_raw, _          = self.self_attn.forward(x_in, x_in, x_in, tgt_mask)
        self_drop, self_m    = self._drop(self_raw, training)
        x1                   = self.add_norm_1.forward(x_in, self_drop)

        cross_raw, cw        = self.cross_attn.forward(x1, enc_output, enc_output, src_mask)
        cross_drop, cross_m  = self._drop(cross_raw, training)
        x2                   = self.add_norm_2.forward(x1, cross_drop)

        ffn_raw              = self.ffn.forward(x2, training)
        ffn_drop, ffn_m      = self._drop(ffn_raw, training)
        x3                   = self.add_norm_3.forward(x2, ffn_drop)

        self._cache = {
            'x_in':    x_in,
            'self_m':  self_m,
            'cross_m': cross_m,
            'ffn_m':   ffn_m,
        }
        return x3, cw

    def backward(self, d_x3):
        c = self._cache

        d_x2_res, d_ffn_drop   = self.add_norm_3.backward(d_x3)
        d_ffn_raw              = self._drop_back(d_ffn_drop, c['ffn_m'])
        d_x2_ffn               = self.ffn.backward(d_ffn_raw)
        d_x2                   = d_x2_res + d_x2_ffn

        d_x1_res, d_cross_drop = self.add_norm_2.backward(d_x2)
        d_cross_raw            = self._drop_back(d_cross_drop, c['cross_m'])
        d_Q, d_K, d_V          = self.cross_attn.backward(d_cross_raw)
        d_x1                   = d_x1_res + d_Q   # Q came from x1
        d_enc                  = d_K + d_V         # K,V came from enc_output

        d_xin_res, d_self_drop = self.add_norm_1.backward(d_x1)
        d_self_raw             = self._drop_back(d_self_drop, c['self_m'])
        d_Qs, d_Ks, d_Vs      = self.self_attn.backward(d_self_raw)
        d_x                    = d_xin_res + d_Qs + d_Ks + d_Vs

        return d_x, d_enc


class Decoder:
    def __init__(self, d_model, num_heads, d_ff, num_layers, vocab_size, dropout=0.1):
        self.layers = [
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]
        scale = xp.sqrt(xp.float32(1.0 / d_model))
        self.output_projection = xp.random.randn(
            d_model, vocab_size
        ).astype(xp.float32) * scale
        self._cache = {}
        self._grads = {}

    def forward(self, x, enc_output, src_mask, tgt_mask, training=True):
        cw = None
        for layer in self.layers:
            x, cw = layer.forward(x, enc_output, src_mask, tgt_mask, training)
        self._cache = {'x': x}
        logits = xp.matmul(x, self.output_projection)
        return logits, cw

    def backward(self, d_logits):
        x     = self._cache['x']
        d_W   = xp.einsum('bsd,bsv->dv', x, d_logits)
        self._grads = {'output_projection': d_W}
        d_x   = xp.matmul(d_logits, self.output_projection.T)

        d_enc = None
        for layer in reversed(self.layers):
            d_x, d_e = layer.backward(d_x)
            d_enc    = d_e if d_enc is None else d_enc + d_e

        return d_x, d_enc