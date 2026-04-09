# demo.py  (GPU-aware inference)

import numpy as np
from backend import xp, to_gpu, to_cpu

SOS_token = 2
EOS_token = 3
PAD_token = 0


# ──────────────────────────────────────────────────────────────────────────────
# core: translate a single sentence
# ──────────────────────────────────────────────────────────────────────────────

def translate(
    sentence,
    input_lang, output_lang,
    encoder, decoder,
    emb_enc, emb_dec,
    pos_enc_enc, pos_enc_dec,
    cfg,
    max_len=50,
):
    """
    Greedy-decode one English sentence → French tokens.
    All intermediate tensors live on the GPU; only the final
    token ids are pulled back to CPU for the word lookup.
    """

    # ── tokenise source on CPU, then send to GPU ─────────────────────
    words   = sentence.strip().split()
    src_ids = [
        input_lang.word2index.get(w, input_lang.word2index.get('UNK', 1))
        for w in words
    ][:cfg.max_seq_len]
    src_len = len(src_ids)

    # shape (1, src_len) — GPU int32
    src      = to_gpu(np.array(src_ids, dtype=np.int32)[np.newaxis, :])
    src_mask = to_gpu(np.zeros((1, 1, 1, src_len), dtype=bool))  # no PADs

    # ── encode once ──────────────────────────────────────────────────
    src_emb    = emb_enc.forward(src)
    src_emb    = pos_enc_enc.forward(src_emb, training=False)
    enc_output = encoder.forward(src_emb, src_mask, training=False)
    # enc_output: (1, src_len, d_model) — GPU

    # ── greedy decode ────────────────────────────────────────────────
    decoded_ids  = [SOS_token]
    attn_weights = None

    for _ in range(max_len):
        # build current target sequence on GPU
        tgt_so_far = to_gpu(
            np.array(decoded_ids, dtype=np.int32)[np.newaxis, :]
        )  # (1, cur_len)

        tgt_emb = emb_dec.forward(tgt_so_far)
        tgt_emb = pos_enc_dec.forward(tgt_emb, training=False)

        # causal mask for current length
        cur_len     = tgt_so_far.shape[1]
        causal_mask = to_gpu(
            np.triu(np.ones((cur_len, cur_len), dtype=bool), k=1)
            [np.newaxis, np.newaxis, :, :]
        )  # (1, 1, cur_len, cur_len)

        logits, step_attn = decoder.forward(
            tgt_emb, enc_output,
            src_mask, causal_mask,
            training=False,
        )
        # logits: (1, cur_len, vocab_size) — GPU

        # take the last position, pull to CPU for argmax
        next_logits = to_cpu(logits[0, -1, :])          # (vocab_size,) numpy
        next_id     = int(np.argmax(next_logits))

        # save cross-attention for the last predicted token
        if step_attn is not None:
            # step_attn: (1, num_heads, cur_len, src_len) — GPU
            attn_weights = to_cpu(
                step_attn[0, :, -1, :].mean(axis=0)     # (src_len,) numpy
            )

        if next_id == EOS_token:
            break

        decoded_ids.append(next_id)

    # ── ids → words (skip SOS) ───────────────────────────────────────
    index2word    = {v: k for k, v in output_lang.word2index.items()}
    decoded_words = [
        index2word.get(i, '<UNK>')
        for i in decoded_ids[1:]
        if i not in (PAD_token, EOS_token)
    ]
    return ' '.join(decoded_words), attn_weights


# ──────────────────────────────────────────────────────────────────────────────
# evaluate a list of (src, expected_tgt) pairs
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(
    test_pairs,
    input_lang, output_lang,
    encoder, decoder,
    emb_enc, emb_dec,
    pos_enc_enc, pos_enc_dec,
    cfg,
):
    results = []
    correct = 0
    SEP     = "─" * 72

    print(f"\n{'TRANSLATION EVALUATION':^72}")
    print(SEP)

    for i, (src, expected) in enumerate(test_pairs, 1):
        predicted, _ = translate(
            src,
            input_lang, output_lang,
            encoder, decoder,
            emb_enc, emb_dec,
            pos_enc_enc, pos_enc_dec,
            cfg,
        )

        match = predicted.strip().lower() == expected.strip().lower()
        if match:
            correct += 1

        mark = "✓" if match else "✗"
        print(f"\n[{i:>3}] {mark}  Source   : {src}")
        print(f"         Expected : {expected}")
        print(f"         Got      : {predicted}")

        results.append({
            'source':    src,
            'expected':  expected,
            'predicted': predicted,
            'exact':     match,
        })

    print(f"\n{SEP}")
    print(f"  Exact match: {correct}/{len(test_pairs)} "
          f"({100*correct/len(test_pairs):.1f}%)")
    print(SEP)
    return results


# ──────────────────────────────────────────────────────────────────────────────
# ASCII attention heatmap  (no matplotlib needed)
# ──────────────────────────────────────────────────────────────────────────────

def show_attention_ascii(src_sentence, translated, attn):
    """attn: numpy (src_len,) averaged over heads for the last decoded token."""
    src_tokens = src_sentence.split()
    if attn is None or len(src_tokens) == 0:
        print("(no attention weights to display)")
        return

    SHADE = ' ░▒▓█'
    print("\nAttention heatmap (last predicted token vs each source word):")
    print("  " + "  ".join(f"{w:>8}" for w in src_tokens))
    row = "  " + "  ".join(
        f"{SHADE[min(int(a*(len(SHADE)-1)), len(SHADE)-1)]:>8}"
        for a in attn[:len(src_tokens)]
    )
    print(row)


# ──────────────────────────────────────────────────────────────────────────────
# demo — call this from main.py after training
# ──────────────────────────────────────────────────────────────────────────────

def demo(
    input_lang, output_lang,
    encoder, decoder,
    emb_enc, emb_dec,
    pos_enc_enc, pos_enc_dec,
    cfg,
):
    """Edit test_pairs freely to add your own sentences."""

    test_pairs = [
       ("her parents love me ",        "Ses parents m adorent "),
        ("her bicycle is blue ",        "Sa bicyclette est bleue "),
        # ("she is beautiful .",           "Elle est belle ."),
        # ("we are happy .",               "Nous sommes heureux ."),
        # ("he runs every day .",          "Il court chaque jour ."),
        # ("i love you .",                 "Je t aime ."),
        # ("She reads a book .",           "Elle lit un livre ."),
        # ("The dog is big .",             "Le chien est grand ."),
    ]

    evaluate(
        test_pairs,
        input_lang, output_lang,
        encoder, decoder,
        emb_enc, emb_dec,
        pos_enc_enc, pos_enc_dec,
        cfg,
    )

    # attention heatmap for the first sentence
    src = test_pairs[0][0]
    translated, attn = translate(
        src,
        input_lang, output_lang,
        encoder, decoder,
        emb_enc, emb_dec,
        pos_enc_enc, pos_enc_dec,
        cfg,
    )
    show_attention_ascii(src, translated, attn)