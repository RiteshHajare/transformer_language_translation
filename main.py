# main.py  (GPU version — Windows-safe)

import multiprocessing
multiprocessing.freeze_support()   # safe to call on all platforms

from helper import prepareData
from model.PositionalEncoding import PositionalEncoding
from model.embedding          import Embedding
from model.encoder_layer      import Encoder
from model.decoder_layer      import Decoder
from training.train           import train
from inference.demo           import demo
import config


def main():
    input_lang, output_lang, pairs = prepareData('eng', 'fra', False)
    print(f"Loaded {len(pairs)} pairs | "
          f"src vocab: {input_lang.n_words} | "
          f"tgt vocab: {output_lang.n_words}")

    emb_enc     = Embedding(input_lang.n_words,  config.cfg.d_model)
    emb_dec     = Embedding(output_lang.n_words, config.cfg.d_model)

    pos_enc_enc = PositionalEncoding(config.cfg.d_model, config.cfg.max_seq_len, dropout=0.1)
    pos_enc_dec = PositionalEncoding(config.cfg.d_model, config.cfg.max_seq_len, dropout=0.1)

    encoder = Encoder(
        d_model    = config.cfg.d_model,
        num_heads  = config.cfg.num_heads,
        d_ff       = config.cfg.d_ff,
        num_layers = config.cfg.num_layers,
        dropout    = config.cfg.dropout,
    )
    decoder = Decoder(
        d_model    = config.cfg.d_model,
        num_heads  = config.cfg.num_heads,
        d_ff       = config.cfg.d_ff,
        num_layers = config.cfg.num_layers,
        vocab_size = output_lang.n_words,
        dropout    = config.cfg.dropout,
    )

    train(pairs, input_lang, output_lang,
          encoder, decoder, emb_enc, emb_dec,
          pos_enc_enc, pos_enc_dec, config.cfg)

    demo(
        input_lang, output_lang,
        encoder, decoder,
        emb_enc, emb_dec,
        pos_enc_enc, pos_enc_dec,
        config.cfg,
    )


# ── Windows requires this guard so worker threads don't
#    re-execute top-level code when they are spawned. ──
if __name__ == '__main__':
    main()