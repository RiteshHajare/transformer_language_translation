import numpy as np
from helper import prepareData
from model.PositionalEncoding import PositionalEncoding
from model.embedding import Embedding 
from model.attention import MultiHeadAttention
from model.encoder_layer import Encoder
from model.decoder_layer import Decoder
from training.train            import train
from inference.demo import demo

# from model import lstm_encoder
# from model import lstm_decoder
from tqdm import tqdm
import config

input_lang, output_lang, pairs = prepareData('eng', 'fra', False)
print(input_lang.name, output_lang.name)
print(pairs[:20])
emb_enc = Embedding(input_lang.n_words,config.cfg.d_model)
mha_encoder = MultiHeadAttention(d_model=config.cfg.d_model,num_heads=config.cfg.num_heads)
# encoder = lstm_encoder.LSTM(emb_dims,25,0.01,input_lang.n_words)

emb_dec = Embedding(output_lang.n_words,config.cfg.d_model)

pos_enc_enc = PositionalEncoding(config.cfg.d_model, config.cfg.max_seq_len, dropout=0.1)
pos_enc_dec = PositionalEncoding(config.cfg.d_model, config.cfg.max_seq_len, dropout=0.1)
# decoder = lstm_decoder.LSTM(emb_dims,25,0.01,output_lang.n_words)
# decoder.setParams(encoder)
# encoder.setParams(decoder)
encoder = Encoder(
    d_model    = config.cfg.d_model,     # 256
    num_heads  = config.cfg.num_heads,   # 8
    d_ff       = config.cfg.d_ff,        # 512
    num_layers = config.cfg.num_layers,  # 3
    dropout    = config.cfg.dropout      # 0.1
)

decoder = Decoder(
    d_model    = config.cfg.d_model,
    num_heads  = config.cfg.num_heads,
    d_ff       = config.cfg.d_ff,
    num_layers = config.cfg.num_layers,
    vocab_size = output_lang.n_words,      # target language vocab
    dropout    = config.cfg.dropout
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

# idx = 0
# while idx<len(pairs):
#     batch_size = min(config.cfg.batch_size,len(pairs)-idx)
#     batch = pairs[idx:idx + batch_size]
#     idx += batch_size

#     max_len_lang1 = max([len(p[0].split(' ')) for p in batch])
#     max_len_lang2 = max([len(p[1].split(' ')) for p in batch])
#     max_len_lang1 = min(max_len_lang1,config.cfg.max_seq_len)
#     max_len_lang2 = min(max_len_lang2,config.cfg.max_seq_len)

#     input_lang_batch = []
#     output_lang_batch = []

#     input_lang_mask = []
#     output_lang_mask = []

#     for p in batch:
#         src_tokens = p[0].split(' ')
#         tgt_tokens = p[1].split(' ')

#         src_ids = [input_lang.word2index[w] for w in src_tokens][:max_len_lang1]
#         tgt_ids = [output_lang.word2index[w] for w in tgt_tokens][:max_len_lang2]

#         src_ids = src_ids + [input_lang.word2index['PAD']] * (max_len_lang1 - len(src_ids))
#         tgt_ids = tgt_ids + [output_lang.word2index['PAD']] * (max_len_lang2 - len(tgt_ids))

#         input_lang_batch.append(src_ids)
#         output_lang_batch.append(tgt_ids)
#     input_lang_batch = np.array(input_lang_batch)
#     output_lang_batch = np.array(output_lang_batch)

    # for p in batch:
    #     src_len = min(len(p[0].split(' ')), max_len_lang1)
    #     tgt_len = min(len(p[1].split(' ')), max_len_lang2)
    #     input_lang_mask.append([1] * src_len + [0] * (max_len_lang1 - src_len))
    #     output_lang_mask.append([1] * tgt_len + [0] * (max_len_lang2 - tgt_len))
    # input_lang_mask = np.array(input_lang_mask)
    # output_lang_mask = np.array(output_lang_mask)

    # input_emb = emb_enc.forward(input_lang_batch)  # this should be size [batch_size, max_len_lang1, emb_dims]
    # output_emb = emb_dec.forward(output_lang_batch) # this should be size [batch_size, max_len_lang2, emb_dims]

    # input_emb  = pos_enc_enc.forward(input_emb,  training=True)  # (B, src_len, d_model)
    # output_emb = pos_enc_dec.forward(output_emb, training=True)  # (B, tgt_len, d_model)

    # src_mask = (input_lang_mask  == 0)[:, np.newaxis, np.newaxis, :]
    # tgt_mask = (output_lang_mask == 0)[:, np.newaxis, np.newaxis, :]

    # ── ENCODER self-attention ──
    # Q = K = V = same input (self-attention)
    # enc_attn_out, enc_weights = mha_encoder.forward(
    #     Q_in = input_emb,
    #     K_in = input_emb,
    #     V_in = input_emb,
    #     mask = src_mask
    # )
    # enc_attn_out: (batch, src_seq_len, d_model)
    # enc_output = encoder.forward(input_emb, src_mask, training=True)

    # logits, cross_weights = decoder.forward(
    #     output_emb, enc_output, src_mask, tgt_mask, training=True
    # )

    # ── DECODER masked self-attention ──
    # dec_self_attn_out, dec_weights = mha_decoder_self.forward(
    #     Q_in = output_emb,
    #     K_in = output_emb,
    #     V_in = output_emb,
    #     mask = tgt_mask        # PAD + causal mask combined
    # )
    # dec_self_attn_out: (batch, tgt_seq_len, d_model)

    # ── DECODER cross-attention ──
    # Q comes from decoder, K and V come from encoder
    # dec_cross_attn_out, cross_weights = mha_decoder_cross.forward(
    #     Q_in = dec_self_attn_out,
    #     K_in = enc_attn_out,   # encoder output
    #     V_in = enc_attn_out,   # encoder output
    #     mask = src_mask        # padding mask only — no causal here
    # )





        





        
