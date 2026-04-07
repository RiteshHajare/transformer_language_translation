# model/decoder_layer.py

import numpy as np
from model.attention    import MultiHeadAttention
from model.add_norm     import AddAndNorm
from model.feed_forward import FeedForward


class DecoderLayer:
    """
    One complete decoder layer (stacked N times).

    Forward flow:
      x
      → masked self-attn(Q=K=V=x, tgt_mask)  → dropout  → Add&Norm  → x1
      → cross-attn(Q=x1, K=enc, V=enc, src_mask) → dropout → Add&Norm → x2
      → ffn(x2)                               → dropout  → Add&Norm  → x3

    Backward is the exact reverse, splitting gradients at each branch.
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.dropout_rate = dropout

        self.self_attn   = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1  = AddAndNorm(d_model)

        self.cross_attn  = MultiHeadAttention(d_model, num_heads)
        self.add_norm_2  = AddAndNorm(d_model)

        self.ffn         = FeedForward(d_model, d_ff, dropout)
        self.add_norm_3  = AddAndNorm(d_model)

        self._cache = {}

    # ------------------------------------------------------------------
    def _dropout(self, x, training):
        """Apply dropout; return (output, mask) — mask is None if not training."""
        if training and self.dropout_rate > 0.0:
            keep = 1.0 - self.dropout_rate
            mask = np.random.binomial(1, keep, x.shape).astype(np.float32)
            return x * mask / keep, mask
        return x, None

    def _dropout_backward(self, d_out, mask):
        """Reverse the dropout applied in _dropout."""
        if mask is not None:
            keep = 1.0 - self.dropout_rate
            return d_out * mask / keep
        return d_out

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, enc_output, src_mask, tgt_mask, training=True):
        """
        x          : (B, T, d_model)
        enc_output : (B, S, d_model)
        src_mask   : (B, 1, 1, S)
        tgt_mask   : (B, 1, T, T)
        Returns    : (B, T, d_model), cross_weights
        """
        x_in = x

        # ── sublayer 1: masked self-attention ──
        self_raw, _ = self.self_attn.forward(
            Q_in=x_in, K_in=x_in, V_in=x_in, mask=tgt_mask
        )
        self_dropped, self_dmask = self._dropout(self_raw, training)
        x1 = self.add_norm_1.forward(x_in, self_dropped)

        # ── sublayer 2: cross-attention ──
        cross_raw, cross_weights = self.cross_attn.forward(
            Q_in=x1, K_in=enc_output, V_in=enc_output, mask=src_mask
        )
        cross_dropped, cross_dmask = self._dropout(cross_raw, training)
        x2 = self.add_norm_2.forward(x1, cross_dropped)

        # ── sublayer 3: feed-forward ──
        ffn_raw              = self.ffn.forward(x2, training)
        ffn_dropped, ffn_dmask = self._dropout(ffn_raw, training)
        x3 = self.add_norm_3.forward(x2, ffn_dropped)

        self._cache = {
            'x_in':       x_in,
            'x1':         x1,
            'self_dmask':  self_dmask,
            'cross_dmask': cross_dmask,
            'ffn_dmask':   ffn_dmask,
            'training':   training,
        }

        return x3, cross_weights

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_x3):
        """
        d_x3 : (B, T, d_model) — gradient of the layer output

        Returns:
            d_x     : (B, T, d_model) — gradient w.r.t. layer input
            d_enc   : (B, S, d_model) — gradient w.r.t. enc_output
                                        (accumulated from K and V in cross-attn)
        """
        c = self._cache

        # ══════════════════════════════════════════════════════════════
        # sublayer 3 backward  (FFN + dropout + Add&Norm 3)
        # ══════════════════════════════════════════════════════════════

        # Add&Norm 3:  x3 = add_norm_3(x2, ffn_dropped)
        d_x2_from_res3, d_ffn_dropped = self.add_norm_3.backward(d_x3)

        # outer FFN dropout backward
        d_ffn_raw = self._dropout_backward(d_ffn_dropped, c['ffn_dmask'])

        # FFN backward (handles its own internal dropout via ._cache)
        d_x2_from_ffn = self.ffn.backward(d_ffn_raw)

        d_x2 = d_x2_from_res3 + d_x2_from_ffn   # (B, T, d_model)

        # ══════════════════════════════════════════════════════════════
        # sublayer 2 backward  (cross-attention + dropout + Add&Norm 2)
        # ══════════════════════════════════════════════════════════════

        # Add&Norm 2:  x2 = add_norm_2(x1, cross_dropped)
        d_x1_from_res2, d_cross_dropped = self.add_norm_2.backward(d_x2)

        # cross-attention dropout backward
        d_cross_raw = self._dropout_backward(d_cross_dropped, c['cross_dmask'])

        # cross-attention backward
        # Q_in=x1, K_in=enc_output, V_in=enc_output
        d_Q_cross, d_K_cross, d_V_cross = self.cross_attn.backward(d_cross_raw)

        d_x1_from_cross = d_Q_cross                  # Q came from x1
        d_enc           = d_K_cross + d_V_cross       # K, V came from enc_output

        d_x1 = d_x1_from_res2 + d_x1_from_cross      # (B, T, d_model)

        # ══════════════════════════════════════════════════════════════
        # sublayer 1 backward  (self-attention + dropout + Add&Norm 1)
        # ══════════════════════════════════════════════════════════════

        # Add&Norm 1:  x1 = add_norm_1(x_in, self_dropped)
        d_xin_from_res1, d_self_dropped = self.add_norm_1.backward(d_x1)

        # self-attention dropout backward
        d_self_raw = self._dropout_backward(d_self_dropped, c['self_dmask'])

        # self-attention backward  (Q=K=V=x_in → sum all three)
        d_Q_self, d_K_self, d_V_self = self.self_attn.backward(d_self_raw)
        d_xin_from_self = d_Q_self + d_K_self + d_V_self

        d_x = d_xin_from_res1 + d_xin_from_self      # (B, T, d_model)

        return d_x, d_enc


class Decoder:
    """
    Full decoder: stack of N DecoderLayers + final linear projection to vocab.
    """

    def __init__(self, d_model, num_heads, d_ff, num_layers,
                 vocab_size, dropout=0.1):
        self.layers = [
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]

        scale = np.sqrt(1.0 / d_model)
        self.output_projection = np.random.randn(
            d_model, vocab_size
        ).astype(np.float32) * scale

        self._cache = {}
        self._grads = {}

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(self, x, enc_output, src_mask, tgt_mask, training=True):
        """
        Returns: logits (B, T, vocab_size), cross_weights from last layer
        """
        cross_weights = None
        for layer in self.layers:
            x, cross_weights = layer.forward(x, enc_output, src_mask, tgt_mask, training)

        # cache x before projection (needed for backward)
        self._cache = {'x_before_proj': x}

        logits = np.matmul(x, self.output_projection)   # (B, T, vocab_size)
        return logits, cross_weights

    # ------------------------------------------------------------------
    # backward
    # ------------------------------------------------------------------
    def backward(self, d_logits):
        """
        d_logits : (B, T, vocab_size) — gradient from loss

        Returns:
            d_output_emb      : gradient w.r.t. decoder input (after PE)
            grad_enc_output   : accumulated gradient w.r.t. encoder output
        Stores grad_output_projection in self._grads.
        """
        x_before_proj = self._cache['x_before_proj']    # (B, T, d_model)

        # ── output projection backward ──
        # logits = x_before_proj @ output_projection
        grad_output_proj = np.einsum('bsd,bsv->dv', x_before_proj, d_logits)
        self._grads = {'output_projection': grad_output_proj}

        # gradient w.r.t. x_before_proj
        d_x = np.matmul(d_logits, self.output_projection.T)   # (B, T, d_model)

        # ── backward through decoder layers (reverse order) ──
        grad_enc_output = None
        for layer in reversed(self.layers):
            d_x, d_enc = layer.backward(d_x)
            if grad_enc_output is None:
                grad_enc_output = d_enc
            else:
                grad_enc_output += d_enc

        # d_x is now gradient w.r.t. decoder input (output_emb)
        return d_x, grad_enc_output