# model/attention.py  (GPU-aware)

import math
from backend import xp


def softmax(x):
    x_max = xp.max(x, axis=-1, keepdims=True)
    e_x   = xp.exp(x - x_max)
    return e_x / xp.sum(e_x, axis=-1, keepdims=True)


def _sdpa_forward(Q, K, V, mask=None):
    d_k     = Q.shape[-1]
    scores  = xp.matmul(Q, K.transpose(0, 1, 3, 2)) / math.sqrt(d_k)
    if mask is not None:
        scores = xp.where(mask, xp.float32(-1e9), scores)
    weights = softmax(scores)
    output  = xp.matmul(weights, V)
    return output, weights


def _sdpa_backward(d_output, Q_h, K_h, V_h, weights, mask=None):
    d_k      = Q_h.shape[-1]
    d_V      = xp.matmul(weights.transpose(0, 1, 3, 2), d_output)
    d_weights = xp.matmul(d_output, V_h.transpose(0, 1, 3, 2))
    d_scores  = weights * (d_weights - (d_weights * weights).sum(axis=-1, keepdims=True))
    d_scores  = d_scores / math.sqrt(d_k)
    if mask is not None:
        d_scores = xp.where(mask, xp.float32(0.0), d_scores)
    d_Q = xp.matmul(d_scores,                    K_h)
    d_K = xp.matmul(d_scores.transpose(0,1,3,2), Q_h)
    return d_Q, d_K, d_V


def scaled_dot_product_attention(Q, K, V, mask=None):
    return _sdpa_forward(Q, K, V, mask)


class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        assert d_model % num_heads == 0
        self.d_model   = d_model
        self.num_heads = num_heads
        self.d_k       = d_model // num_heads
        self.d_v       = d_model // num_heads

        scale   = 1.0 / math.sqrt(d_model)
        # initialise on GPU directly
        self.WQ = xp.random.randn(d_model, d_model).astype(xp.float32) * scale
        self.WK = xp.random.randn(d_model, d_model).astype(xp.float32) * scale
        self.WV = xp.random.randn(d_model, d_model).astype(xp.float32) * scale
        self.WO = xp.random.randn(d_model, d_model).astype(xp.float32) * scale

        self._cache = {}
        self._grads = {}

    def split_heads(self, x):
        B, S, _ = x.shape
        return x.reshape(B, S, self.num_heads, self.d_k).transpose(0, 2, 1, 3)

    def combine_heads(self, x):
        B, H, S, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, S, self.d_model)

    def forward(self, Q_in, K_in, V_in, mask=None):
        Q = xp.matmul(Q_in, self.WQ)
        K = xp.matmul(K_in, self.WK)
        V = xp.matmul(V_in, self.WV)

        Q_h = self.split_heads(Q)
        K_h = self.split_heads(K)
        V_h = self.split_heads(V)

        attn_out, weights = _sdpa_forward(Q_h, K_h, V_h, mask)
        concat = self.combine_heads(attn_out)
        output = xp.matmul(concat, self.WO)

        self._cache = {
            'Q_in': Q_in, 'K_in': K_in, 'V_in': V_in,
            'Q_h':  Q_h,  'K_h':  K_h,  'V_h':  V_h,
            'weights': weights, 'concat': concat, 'mask': mask,
        }
        return output, weights

    def backward(self, d_output):
        c = self._cache
        d_WO      = xp.einsum('bsi,bsj->ij', c['concat'], d_output)
        d_concat  = xp.matmul(d_output, self.WO.T)
        d_attn_out = self.split_heads(d_concat)

        d_Q_h, d_K_h, d_V_h = _sdpa_backward(
            d_attn_out, c['Q_h'], c['K_h'], c['V_h'], c['weights'], c['mask']
        )

        d_Q = self.combine_heads(d_Q_h)
        d_K = self.combine_heads(d_K_h)
        d_V = self.combine_heads(d_V_h)

        d_WQ   = xp.einsum('bsi,bsj->ij', c['Q_in'], d_Q)
        d_WK   = xp.einsum('bsi,bsj->ij', c['K_in'], d_K)
        d_WV   = xp.einsum('bsi,bsj->ij', c['V_in'], d_V)
        d_Q_in = xp.matmul(d_Q, self.WQ.T)
        d_K_in = xp.matmul(d_K, self.WK.T)
        d_V_in = xp.matmul(d_V, self.WV.T)

        self._grads = {'WQ': d_WQ, 'WK': d_WK, 'WV': d_WV, 'WO': d_WO}
        return d_Q_in, d_K_in, d_V_in