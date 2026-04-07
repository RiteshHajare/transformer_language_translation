# training/train.py

import numpy as np
import tqdm
from training.loss      import cross_entropy_loss, cross_entropy_grad
from training.scheduler import WarmupScheduler
from training.optimizer import AdamOptimizer

SOS_token = 2
EOS_token = 3
PAD_token = 0


# ──────────────────────────────────────────────────────────────────────────────
# parameter-update helpers
# ──────────────────────────────────────────────────────────────────────────────

def _clip(g, limit=1.0):
    """Gradient clipping — applied per weight matrix."""
    return np.clip(g, -limit, limit)


def _update_mha(opt, mha, lr):
    """Update all four weight matrices of a MultiHeadAttention block."""
    for key, param in [('WQ', mha.WQ), ('WK', mha.WK),
                       ('WV', mha.WV), ('WO', mha.WO)]:
        opt.update(param, _clip(mha._grads[key]), lr)


def _update_add_norm(opt, an, lr):
    """Update gamma and beta of an AddAndNorm block."""
    opt.update(an.norm.gamma, _clip(an.norm._grads['gamma']), lr)
    opt.update(an.norm.beta,  _clip(an.norm._grads['beta']),  lr)


def _update_ffn(opt, ffn, lr):
    """Update W1, b1, W2, b2 of a FeedForward block."""
    opt.update(ffn.W1, _clip(ffn._grads['W1']), lr)
    opt.update(ffn.b1, _clip(ffn._grads['b1']), lr)
    opt.update(ffn.W2, _clip(ffn._grads['W2']), lr)
    opt.update(ffn.b2, _clip(ffn._grads['b2']), lr)


def _update_encoder_layer(opt, layer, lr):
    _update_mha(opt, layer.self_attn,  lr)
    _update_add_norm(opt, layer.add_norm_1, lr)
    _update_add_norm(opt, layer.add_norm_2, lr)
    _update_ffn(opt, layer.ffn, lr)


def _update_decoder_layer(opt, layer, lr):
    _update_mha(opt, layer.self_attn,   lr)
    _update_mha(opt, layer.cross_attn,  lr)
    _update_add_norm(opt, layer.add_norm_1, lr)
    _update_add_norm(opt, layer.add_norm_2, lr)
    _update_add_norm(opt, layer.add_norm_3, lr)
    _update_ffn(opt, layer.ffn, lr)


# ──────────────────────────────────────────────────────────────────────────────
# training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(pairs, input_lang, output_lang,
          encoder, decoder, emb_enc, emb_dec,
          pos_enc_enc, pos_enc_dec, config):

    scheduler = WarmupScheduler(
        d_model      = config.d_model,
        warmup_steps = config.warmup_steps
    )
    optimizer = AdamOptimizer(beta1=0.9, beta2=0.98, eps=1e-9)

    PAD_ID = PAD_token

    for epoch in tqdm.tqdm(range(config.epochs)):

        total_loss    = 0.0
        total_correct = 0
        total_tokens  = 0
        n_batches     = 0

        # shuffle pairs each epoch
        indices = np.random.permutation(len(pairs))
        pairs   = [pairs[i] for i in indices]

        idx = 0
        while idx < len(pairs):

            # ──────────────────────────────────────────────────────────
            # STEP 1: build batch
            # ──────────────────────────────────────────────────────────
            batch_size = min(config.batch_size, len(pairs) - idx)
            batch      = pairs[idx:idx + batch_size]
            idx       += batch_size

            max_len_src = min(
                max(len(p[0].split()) for p in batch),
                config.max_seq_len
            )
            max_len_tgt = min(
                max(len(p[1].split()) for p in batch) + 2,   # +2 for SOS/EOS
                config.max_seq_len
            )

            input_lang_batch  = []
            output_lang_batch = []
            input_lang_mask   = []
            output_lang_mask  = []

            for p in batch:
                src_ids = [
                    input_lang.word2index.get(w, input_lang.word2index['UNK'])
                    for w in p[0].split()
                ][:max_len_src]

                tgt_ids = (
                    [SOS_token]
                    + [output_lang.word2index.get(w, output_lang.word2index['UNK'])
                       for w in p[1].split()]
                    + [EOS_token]
                )[:max_len_tgt]

                src_pad = src_ids + [PAD_ID] * (max_len_src - len(src_ids))
                tgt_pad = tgt_ids + [PAD_ID] * (max_len_tgt - len(tgt_ids))

                input_lang_batch.append(src_pad)
                output_lang_batch.append(tgt_pad)

                input_lang_mask.append( [1]*len(src_ids) + [0]*(max_len_src - len(src_ids)))
                output_lang_mask.append([1]*len(tgt_ids) + [0]*(max_len_tgt - len(tgt_ids)))

            input_lang_batch  = np.array(input_lang_batch,  dtype=np.int32)
            output_lang_batch = np.array(output_lang_batch, dtype=np.int32)
            input_lang_mask   = np.array(input_lang_mask,   dtype=np.float32)
            output_lang_mask  = np.array(output_lang_mask,  dtype=np.float32)

            # ──────────────────────────────────────────────────────────
            # STEP 2: teacher-forced target split
            # output_lang_batch row: [SOS, w1, w2, ..., EOS, PAD...]
            # decoder_input:        [SOS, w1, w2, ..., PAD]   (drop last)
            # labels:               [w1,  w2, ..., EOS, PAD]  (drop first)
            # ──────────────────────────────────────────────────────────
            decoder_input = output_lang_batch[:, :-1]   # (B, T-1)
            labels        = output_lang_batch[:, 1:]    # (B, T-1)

            # ──────────────────────────────────────────────────────────
            # STEP 3: build masks
            # ──────────────────────────────────────────────────────────
            src_mask     = (input_lang_mask == 0)[:, np.newaxis, np.newaxis, :]
            tgt_pad_mask = (decoder_input == PAD_ID)[:, np.newaxis, np.newaxis, :]

            tgt_seq_len = decoder_input.shape[1]
            causal_mask = np.triu(
                np.ones((tgt_seq_len, tgt_seq_len), dtype=bool), k=1
            )[np.newaxis, np.newaxis, :, :]
            causal_mask = np.broadcast_to(
                causal_mask, (batch_size, 1, tgt_seq_len, tgt_seq_len)
            ).copy()

            tgt_mask = tgt_pad_mask | causal_mask

            # ──────────────────────────────────────────────────────────
            # STEP 4: forward pass
            # ──────────────────────────────────────────────────────────

            # encoder side
            input_emb  = pos_enc_enc.forward(
                emb_enc.forward(input_lang_batch), training=True
            )   # (B, src_len, d_model)

            enc_output = encoder.forward(input_emb, src_mask, training=True)
            # (B, src_len, d_model)

            # decoder side
            output_emb = pos_enc_dec.forward(
                emb_dec.forward(decoder_input), training=True
            )   # (B, T-1, d_model)

            logits, _ = decoder.forward(
                output_emb, enc_output, src_mask, tgt_mask, training=True
            )   # (B, T-1, vocab_size)

            # ──────────────────────────────────────────────────────────
            # STEP 5: loss
            # ──────────────────────────────────────────────────────────
            loss, n_correct, n_total = cross_entropy_loss(
                logits, labels,
                pad_id         = PAD_ID,
                label_smoothing = config.label_smoothing
            )

            # ──────────────────────────────────────────────────────────
            # STEP 6: gradient of loss w.r.t. logits
            # ──────────────────────────────────────────────────────────
            grad_logits = cross_entropy_grad(
                logits, labels,
                pad_id          = PAD_ID,
                label_smoothing = config.label_smoothing
            )   # (B, T-1, vocab_size)

            # ──────────────────────────────────────────────────────────
            # STEP 7: get current learning rate
            # ──────────────────────────────────────────────────────────
            lr = scheduler.step()

            # ──────────────────────────────────────────────────────────
            # STEP 8: backward through decoder
            # ──────────────────────────────────────────────────────────
            # Decoder.backward() handles:
            #   • output_projection gradient
            #   • reversed loop through all DecoderLayers
            # Returns gradient w.r.t. decoder input (output_emb)
            # and accumulated gradient w.r.t. enc_output.
            d_output_emb, grad_enc_output = decoder.backward(grad_logits)
            # d_output_emb  : (B, T-1, d_model)
            # grad_enc_output: (B, src_len, d_model)

            # update output projection
            optimizer.update(
                decoder.output_projection,
                _clip(decoder._grads['output_projection']),
                lr
            )

            # update all decoder layer weights
            for layer in decoder.layers:
                _update_decoder_layer(optimizer, layer, lr)

            # ──────────────────────────────────────────────────────────
            # STEP 9: backward through decoder positional encoding
            #         and decoder embedding
            # ──────────────────────────────────────────────────────────
            d_dec_emb = pos_enc_dec.backward(d_output_emb)   # (B, T-1, d_model)

            emb_dec.backward(decoder_input, d_dec_emb)
            optimizer.update(
                emb_dec.embedding_matrix,
                _clip(emb_dec.dembedding_matrix),
                lr
            )

            # ──────────────────────────────────────────────────────────
            # STEP 10: backward through encoder
            # ──────────────────────────────────────────────────────────
            # Encoder.backward() runs the reversed loop over EncoderLayers.
            # Returns gradient w.r.t. encoder input (input_emb).
            d_input_emb = encoder.backward(grad_enc_output)  # (B, src_len, d_model)

            # update all encoder layer weights
            for layer in encoder.layers:
                _update_encoder_layer(optimizer, layer, lr)

            # ──────────────────────────────────────────────────────────
            # STEP 11: backward through encoder positional encoding
            #          and encoder embedding
            # ──────────────────────────────────────────────────────────
            d_enc_emb = pos_enc_enc.backward(d_input_emb)    # (B, src_len, d_model)

            emb_enc.backward(input_lang_batch, d_enc_emb)
            optimizer.update(
                emb_enc.embedding_matrix,
                _clip(emb_enc.dembedding_matrix),
                lr
            )

            # accumulate metrics
            total_loss    += loss
            total_correct += n_correct
            total_tokens  += n_total
            n_batches     += 1

        # ── epoch summary ──
        avg_loss = total_loss / n_batches
        accuracy = total_correct / (total_tokens + 1e-8) * 100
        print(
            f"Epoch {epoch+1:3d}/{config.epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Acc: {accuracy:.2f}% | "
            f"LR: {scheduler.current_lr():.6f} | "
            f"Tokens: {total_tokens}"
        )