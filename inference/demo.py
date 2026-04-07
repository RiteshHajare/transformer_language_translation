# inference.py

import numpy as np
import math

SOS_token = 2
EOS_token = 3
PAD_token = 0


def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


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

    Args:
        sentence   : str  e.g. "Her parents love me ."
        input_lang : Lang object (source — English)
        output_lang: Lang object (target — French)
        ...rest    : model components from main.py
        max_len    : hard stop if EOS never appears

    Returns:
        translated : str  — decoded French sentence
        attn_weights: (tgt_len, src_len) — cross-attention for last decoder layer
    """

    # ── tokenise source ──────────────────────────────────────────────
    words = sentence.strip().split()
    src_ids = [
        input_lang.word2index.get(w, input_lang.word2index.get('UNK', 1))
        for w in words
    ][:cfg.max_seq_len]
    src_len = len(src_ids)

    src = np.array(src_ids, dtype=np.int32)[np.newaxis, :]   # (1, src_len)

    # ── encode ───────────────────────────────────────────────────────
    src_emb    = emb_enc.forward(src)                          # (1, src_len, d_model)
    src_emb    = pos_enc_enc.forward(src_emb, training=False)  # no dropout at test time
    src_mask   = np.zeros((1, 1, 1, src_len), dtype=bool)      # no PADs → nothing masked
    enc_output = encoder.forward(src_emb, src_mask, training=False)
    # enc_output: (1, src_len, d_model)

    # ── greedy decode ────────────────────────────────────────────────
    # Start with [SOS]; keep extending one token at a time.
    decoded_ids  = [SOS_token]
    attn_weights = None   # will capture cross-attention from last step

    for _ in range(max_len):
        tgt_so_far = np.array(decoded_ids, dtype=np.int32)[np.newaxis, :]
        # tgt_so_far: (1, cur_len)

        # embed & positional-encode the partial target
        tgt_emb  = emb_dec.forward(tgt_so_far)                      # (1, cur_len, d_model)
        tgt_emb  = pos_enc_dec.forward(tgt_emb, training=False)

        # build causal mask for current length
        cur_len     = tgt_so_far.shape[1]
        causal_mask = np.triu(
            np.ones((cur_len, cur_len), dtype=bool), k=1
        )[np.newaxis, np.newaxis, :, :]   # (1, 1, cur_len, cur_len)

        # decode one step
        logits, step_attn = decoder.forward(
            tgt_emb, enc_output,
            src_mask, causal_mask,
            training=False
        )
        # logits: (1, cur_len, vocab_size)
        # we only care about the LAST position — it predicts the next token
        next_logits = logits[0, -1, :]           # (vocab_size,)
        next_id     = int(np.argmax(next_logits))

        # save the cross-attention map for the newly predicted token
        # step_attn shape: (1, num_heads, cur_len, src_len)
        # take the last query position, average over heads
        if step_attn is not None:
            attn_weights = step_attn[0, :, -1, :].mean(axis=0)  # (src_len,)

        if next_id == EOS_token:
            break

        decoded_ids.append(next_id)

    # ── convert ids → words (skip SOS) ──────────────────────────────
    index2word = {v: k for k, v in output_lang.word2index.items()}
    decoded_words = [
        index2word.get(i, '<UNK>')
        for i in decoded_ids[1:]   # skip SOS
        if i not in (PAD_token, EOS_token)
    ]
    translated = ' '.join(decoded_words)

    return translated, attn_weights


# ──────────────────────────────────────────────────────────────────────────────
# evaluate a list of (src, expected_tgt) pairs and print a report
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(
    test_pairs,
    input_lang, output_lang,
    encoder, decoder,
    emb_enc, emb_dec,
    pos_enc_enc, pos_enc_dec,
    cfg,
):
    """
    Translate every pair in test_pairs and print side-by-side results.

    Args:
        test_pairs : list of (src_str, tgt_str)

    Prints a formatted table and returns a list of result dicts.
    """

    results = []
    correct = 0

    SEP = "─" * 72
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

        # simple exact-match (after lowercasing)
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
    print(f"  Exact match accuracy: {correct}/{len(test_pairs)} "
          f"({100*correct/len(test_pairs):.1f}%)")
    print(SEP)

    return results


# ──────────────────────────────────────────────────────────────────────────────
# show attention heatmap in the terminal (ASCII art, no matplotlib needed)
# ──────────────────────────────────────────────────────────────────────────────

def show_attention_ascii(src_sentence, translated, attn):
    """
    Prints a simple ASCII attention heatmap.
    attn: (src_len,) — already averaged over heads for the last decoded token.
    """
    src_tokens = src_sentence.split()
    tgt_tokens = translated.split()

    if attn is None or len(src_tokens) == 0:
        print("(no attention weights to display)")
        return

    SHADE = ' ░▒▓█'

    print("\nAttention (last token vs source):")
    print("  src →  " + "  ".join(f"{w:>8}" for w in src_tokens))
    for j, tw in enumerate(tgt_tokens):
        # reuse the stored attn for the last token; ideally you'd cache
        # all steps — this is intentionally simple
        row = " ".join(
            SHADE[min(int(a * (len(SHADE) - 1)), len(SHADE) - 1)]
            for a in attn[:len(src_tokens)]
        )
        print(f"  {tw:>6}: {row}")
        break   # only show last step without full cache


# ──────────────────────────────────────────────────────────────────────────────
# quick single-sentence demo (call this from main.py after training)
# ──────────────────────────────────────────────────────────────────────────────

def demo(
    input_lang, output_lang,
    encoder, decoder,
    emb_enc, emb_dec,
    pos_enc_enc, pos_enc_dec,
    cfg,
):
    """
    A small hand-picked set of sentences you can customise freely.
    Add or remove any (english, expected_french) pairs.
    """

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

    # also show attention for the first sentence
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