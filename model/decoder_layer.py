# model/decoder_layer.py

import numpy as np
from model.attention    import MultiHeadAttention
from model.add_norm     import AddAndNorm
from model.feed_forward import FeedForward


class DecoderLayer:
    """
    One complete decoder layer. Stacked N=3 times.

    Flow:
      x
      → Masked Self-Attention(Q=K=V=x, tgt_mask)
      → Add & Norm
      → Cross-Attention(Q=x, K=enc_out, V=enc_out, src_mask)
      → Add & Norm
      → FeedForward
      → Add & Norm
      → output
    """

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        self.dropout_rate = dropout

        # sublayer 1: masked self-attention
        # decoder tokens attend to each other (with causal mask)
        self.self_attn  = MultiHeadAttention(d_model, num_heads)
        self.add_norm_1 = AddAndNorm(d_model)

        # sublayer 2: cross-attention
        # decoder queries attend to encoder keys/values
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.add_norm_2 = AddAndNorm(d_model)

        # sublayer 3: feed-forward
        self.ffn        = FeedForward(d_model, d_ff, dropout)
        self.add_norm_3 = AddAndNorm(d_model)

    def _apply_dropout(self, x, training):
        """Helper: apply dropout to a tensor during training."""
        if training and self.dropout_rate > 0.0:
            keep = 1.0 - self.dropout_rate
            mask = np.random.binomial(1, keep, x.shape).astype(np.float32)
            return x * mask / keep
        return x

    def forward(self, x, enc_output, src_mask, tgt_mask, training=True):
        """
        Args:
            x          : (batch, tgt_seq_len, d_model)
                         target embeddings + positional encoding
            enc_output : (batch, src_seq_len, d_model)
                         final output of the encoder — used as K, V
            src_mask   : (batch, 1, 1, src_seq_len)
                         True where source PAD — used in cross-attention
            tgt_mask   : (batch, 1, tgt_seq_len, tgt_seq_len)
                         True where target PAD or future position
                         used in masked self-attention
            training   : bool

        Returns:
            (batch, tgt_seq_len, d_model)
        """

        # ── sublayer 1: masked self-attention ──
        # decoder attends to its own previous tokens
        # Q=K=V all come from x (decoder input)
        # tgt_mask blocks both PAD positions and future positions
        self_attn_out, _ = self.self_attn.forward(
            Q_in = x,
            K_in = x,
            V_in = x,
            mask = tgt_mask    # (batch, 1, tgt_len, tgt_len)
        )
        # (batch, tgt_seq_len, d_model)

        self_attn_out = self._apply_dropout(self_attn_out, training)

        # residual: original x skips over self-attention
        x = self.add_norm_1.forward(x, self_attn_out)
        # x shape: (batch, tgt_seq_len, d_model)

        # ── sublayer 2: cross-attention ──
        # Q comes from decoder (what we're generating)
        # K and V come from encoder output (source sentence understanding)
        # src_mask blocks PAD positions in the SOURCE sentence
        cross_attn_out, cross_weights = self.cross_attn.forward(
            Q_in = x,            # (batch, tgt_seq_len, d_model) decoder queries
            K_in = enc_output,   # (batch, src_seq_len, d_model) encoder keys
            V_in = enc_output,   # (batch, src_seq_len, d_model) encoder values
            mask = src_mask      # (batch, 1, 1, src_seq_len)
        )
        # cross_attn_out shape: (batch, tgt_seq_len, d_model)
        # cross_weights  shape: (batch, num_heads, tgt_seq_len, src_seq_len)
        # cross_weights tells us which source tokens each target token attended to
        # very useful for visualizing what the model learned

        cross_attn_out = self._apply_dropout(cross_attn_out, training)

        # residual: x (after sublayer 1) skips over cross-attention
        x = self.add_norm_2.forward(x, cross_attn_out)
        # x shape: (batch, tgt_seq_len, d_model)

        # ── sublayer 3: feed-forward ──
        ffn_out = self.ffn.forward(x, training)
        # ffn_out shape: (batch, tgt_seq_len, d_model)

        ffn_out = self._apply_dropout(ffn_out, training)

        # residual: x (after sublayer 2) skips over FFN
        x = self.add_norm_3.forward(x, ffn_out)
        # x shape: (batch, tgt_seq_len, d_model)

        return x, cross_weights


class Decoder:
    """
    Full decoder = stack of N DecoderLayers + final linear projection.
    """

    def __init__(self, d_model, num_heads, d_ff, num_layers,
                 vocab_size, dropout=0.1):
        self.layers = [
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ]

        # final linear projection: d_model → vocab_size
        # converts each token vector to a score over the whole vocabulary
        # shape: (d_model, vocab_size) = (256, 8000)
        scale = np.sqrt(1.0 / d_model)
        self.output_projection = np.random.randn(
            d_model, vocab_size
        ).astype(np.float32) * scale

    def forward(self, x, enc_output, src_mask, tgt_mask, training=True):
        """
        Args:
            x          : (batch, tgt_seq_len, d_model) — target embeddings + PE
            enc_output : (batch, src_seq_len, d_model) — encoder final output
            src_mask   : (batch, 1, 1, src_seq_len)
            tgt_mask   : (batch, 1, tgt_seq_len, tgt_seq_len)
            training   : bool

        Returns:
            logits        : (batch, tgt_seq_len, vocab_size)
                            raw scores — pass through softmax to get probs
            cross_weights : cross-attention weights from last layer
                            (batch, num_heads, tgt_seq_len, src_seq_len)
                            useful for visualization
        """
        cross_weights = None

        # pass through each decoder layer
        for layer in self.layers:
            x, cross_weights = layer.forward(
                x, enc_output, src_mask, tgt_mask, training
            )
        # x shape: (batch, tgt_seq_len, d_model)

        # project to vocabulary scores
        # (batch, tgt_seq_len, d_model) · (d_model, vocab_size)
        # → (batch, tgt_seq_len, vocab_size)
        logits = np.matmul(x, self.output_projection)

        return logits, cross_weights