# training/train.py

import numpy as np
from training.loss      import cross_entropy_loss, cross_entropy_grad
from training.scheduler import WarmupScheduler
from training.optimizer import AdamOptimizer

SOS_token = 2
EOS_token = 3
PAD_token = 0


def collect_params(encoder, decoder, emb_enc, emb_dec):
    """
    Collect all learnable weight matrices into one flat list.
    Positional encoding has no params — excluded.
    """
    params = []

    # embedding weights
    params.append(emb_enc.weight)
    params.append(emb_dec.weight)

    # encoder layers
    for layer in encoder.layers:
        params += [
            layer.self_attn.WQ, layer.self_attn.WK,
            layer.self_attn.WV, layer.self_attn.WO
        ]
        params += [layer.add_norm_1.norm.gamma, layer.add_norm_1.norm.beta]
        params += [layer.add_norm_2.norm.gamma, layer.add_norm_2.norm.beta]
        params += [layer.ffn.W1, layer.ffn.b1, layer.ffn.W2, layer.ffn.b2]

    # decoder layers
    for layer in decoder.layers:
        params += [
            layer.self_attn.WQ,  layer.self_attn.WK,
            layer.self_attn.WV,  layer.self_attn.WO
        ]
        params += [
            layer.cross_attn.WQ, layer.cross_attn.WK,
            layer.cross_attn.WV, layer.cross_attn.WO
        ]
        params += [layer.add_norm_1.norm.gamma, layer.add_norm_1.norm.beta]
        params += [layer.add_norm_2.norm.gamma, layer.add_norm_2.norm.beta]
        params += [layer.add_norm_3.norm.gamma, layer.add_norm_3.norm.beta]
        params += [layer.ffn.W1, layer.ffn.b1, layer.ffn.W2, layer.ffn.b2]

    # output projection
    params.append(decoder.output_projection)

    return params


def train(pairs, input_lang, output_lang,
          encoder, decoder, emb_enc, emb_dec,
          pos_enc_enc, pos_enc_dec, config):

    scheduler = WarmupScheduler(
        d_model      = config.d_model,
        warmup_steps = config.warmup_steps
    )
    optimizer = AdamOptimizer(beta1=0.9, beta2=0.98, eps=1e-9)

    PAD_ID = PAD_token

    for epoch in range(config.epochs):

        total_loss    = 0.0
        total_correct = 0
        total_tokens  = 0
        n_batches     = 0

        # shuffle pairs each epoch
        indices = np.random.permutation(len(pairs))
        pairs   = [pairs[i] for i in indices]

        idx = 0
        while idx < len(pairs):

            # ── STEP 1: build batch ──
            batch_size = min(config.batch_size, len(pairs) - idx)
            batch      = pairs[idx:idx + batch_size]
            idx       += batch_size

            max_len_src = min(
                max(len(p[0].split()) for p in batch),
                config.max_seq_len
            )
            # +2 to make room for SOS and EOS tokens
            max_len_tgt = min(
                max(len(p[1].split()) for p in batch) + 2,
                config.max_seq_len
            )

            input_lang_batch  = []
            output_lang_batch = []
            input_lang_mask   = []
            output_lang_mask  = []

            for p in batch:
                # source — no SOS/EOS needed on encoder side
                src_ids = [
                    input_lang.word2index.get(w, input_lang.word2index['UNK'])
                    for w in p[0].split()
                ][:max_len_src]

                # target — prepend SOS, append EOS, then truncate
                # result: [SOS, w1, w2, w3, EOS]
                tgt_ids = (
                    [SOS_token] +
                    [output_lang.word2index.get(w, output_lang.word2index['UNK'])
                     for w in p[1].split()] +
                    [EOS_token]
                )[:max_len_tgt]

                # pad both to their respective max lengths
                src_pad = src_ids + [PAD_ID] * (max_len_src - len(src_ids))
                tgt_pad = tgt_ids + [PAD_ID] * (max_len_tgt - len(tgt_ids))

                input_lang_batch.append(src_pad)
                output_lang_batch.append(tgt_pad)
                # output_lang_batch row: [SOS, w1, w2, w3, EOS, PAD, PAD]

                src_len = len(src_ids)
                tgt_len = len(tgt_ids)
                input_lang_mask.append( [1]*src_len + [0]*(max_len_src - src_len))
                output_lang_mask.append([1]*tgt_len + [0]*(max_len_tgt - tgt_len))

            input_lang_batch  = np.array(input_lang_batch,  dtype=np.int32)
            output_lang_batch = np.array(output_lang_batch, dtype=np.int32)
            input_lang_mask   = np.array(input_lang_mask,   dtype=np.float32)
            output_lang_mask  = np.array(output_lang_mask,  dtype=np.float32)

            # ── STEP 2: split target BEFORE anything else ──
            #
            # output_lang_batch: [SOS, w1, w2, w3, EOS, PAD]
            #
            # decoder_input — drop last token (EOS or last PAD):
            #   [SOS, w1, w2, w3, PAD]
            #   this is what the decoder receives as input
            #
            # labels — drop first token (SOS):
            #   [w1, w2, w3, EOS, PAD]
            #   this is what the decoder must predict at each position
            #
            # alignment:
            #   decoder sees SOS    → must predict w1
            #   decoder sees w1     → must predict w2
            #   decoder sees w2     → must predict w3
            #   decoder sees w3     → must predict EOS
            #
            decoder_input = output_lang_batch[:, :-1]   # (batch, tgt_seq_len-1)
            labels        = output_lang_batch[:, 1:]    # (batch, tgt_seq_len-1)

            # ── STEP 3: build masks ──

            # source padding mask — True where PAD in source
            # shape: (batch, 1, 1, src_seq_len)
            src_mask = (input_lang_mask == 0)[:, np.newaxis, np.newaxis, :]

            # target padding mask — built from decoder_input, NOT output_lang_batch
            # shape: (batch, 1, 1, tgt_seq_len-1)
            tgt_pad_mask = (decoder_input == PAD_ID)[:, np.newaxis, np.newaxis, :]

            # causal mask — prevents decoder from seeing future positions
            # shape: (batch, 1, tgt_seq_len-1, tgt_seq_len-1)
            tgt_seq_len = decoder_input.shape[1]
            causal_mask = np.triu(
                np.ones((tgt_seq_len, tgt_seq_len), dtype=bool), k=1
            )[np.newaxis, np.newaxis, :, :]
            causal_mask = np.broadcast_to(
                causal_mask,
                (batch_size, 1, tgt_seq_len, tgt_seq_len)
            ).copy()

            # combine: block position if PAD OR if future token
            tgt_mask = tgt_pad_mask | causal_mask
            # shape: (batch, 1, tgt_seq_len-1, tgt_seq_len-1)

            # ── STEP 4: forward pass ──

            # encoder side — full source sentence
            input_emb  = pos_enc_enc.forward(
                emb_enc.forward(input_lang_batch),   # (batch, src_len)
                training=True
            )   # (batch, src_len, d_model)

            # decoder side — decoder_input (shifted right, starts with SOS)
            output_emb = pos_enc_dec.forward(
                emb_dec.forward(decoder_input),      # (batch, tgt_len-1)
                training=True
            )   # (batch, tgt_len-1, d_model)

            # encode source
            enc_output = encoder.forward(
                input_emb, src_mask, training=True
            )   # (batch, src_len, d_model)

            # decode — Q from decoder, K/V from encoder
            logits, _ = decoder.forward(
                output_emb, enc_output,
                src_mask, tgt_mask,
                training=True
            )   # (batch, tgt_len-1, vocab_size)

            # ── STEP 5: loss ──
            # logits and labels are already aligned — no further slicing needed
            # logits[b, t, :] = scores for position t
            # labels[b, t]    = correct token at position t
            loss, n_correct, n_total = cross_entropy_loss(
                logits, labels,
                pad_id=PAD_ID,
                label_smoothing=config.label_smoothing
            )

            # ── STEP 6: backward pass ──
            # gradient of loss w.r.t. logits
            grad_logits = cross_entropy_grad(
                logits, labels,
                pad_id=PAD_ID,
                label_smoothing=config.label_smoothing
            )   # (batch, tgt_len-1, vocab_size)

            # gradient w.r.t. output projection
            # logits = output_emb · output_projection
            # dL/d_output_projection = output_emb^T · grad_logits
            # output_emb: (batch, tgt_len-1, d_model)
            # grad_logits: (batch, tgt_len-1, vocab_size)
            # result: (d_model, vocab_size)
            grad_output_proj = np.einsum(
                'bsd,bsv->dv',
                output_emb,
                grad_logits
            )

            # ── STEP 7: update learning rate and weights ──
            lr = scheduler.step()
            optimizer.update(decoder.output_projection, grad_output_proj, lr)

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