# training/train.py  (GPU + parallel CPU pipeline)
#
# CPU workers build batches in background (dataloader.py).
# GPU runs forward + backward while next batch is being prepared.
# NumPy arrays are transferred to GPU with to_gpu() before each step.

import numpy as np
from backend              import xp, to_gpu, sync, GPU_AVAILABLE
from training.loss        import cross_entropy_loss, cross_entropy_grad
from training.scheduler   import WarmupScheduler
from training.optimizer   import AdamOptimizer
from training.dataloader  import DataLoader
import multiprocessing as mp
import time
import tqdm

SOS_token = 2
EOS_token = 3
PAD_token = 0

GRAD_CLIP = 1.0


# ──────────────────────────────────────────────────────────────────────────────
# parameter update helpers  (same as before, but xp-aware)
# ──────────────────────────────────────────────────────────────────────────────

def _clip(g):
    return xp.clip(g, -GRAD_CLIP, GRAD_CLIP)


def _upd_mha(opt, mha, lr):
    for key, p in [('WQ', mha.WQ), ('WK', mha.WK),
                   ('WV', mha.WV), ('WO', mha.WO)]:
        opt.update(p, _clip(mha._grads[key]), lr)


def _upd_an(opt, an, lr):
    opt.update(an.norm.gamma, _clip(an.norm._grads['gamma']), lr)
    opt.update(an.norm.beta,  _clip(an.norm._grads['beta']),  lr)


def _upd_ffn(opt, ffn, lr):
    opt.update(ffn.W1, _clip(ffn._grads['W1']), lr)
    opt.update(ffn.b1, _clip(ffn._grads['b1']), lr)
    opt.update(ffn.W2, _clip(ffn._grads['W2']), lr)
    opt.update(ffn.b2, _clip(ffn._grads['b2']), lr)


def _upd_enc_layer(opt, layer, lr):
    _upd_mha(opt, layer.self_attn, lr)
    _upd_an(opt, layer.add_norm_1, lr)
    _upd_an(opt, layer.add_norm_2, lr)
    _upd_ffn(opt, layer.ffn, lr)


def _upd_dec_layer(opt, layer, lr):
    _upd_mha(opt, layer.self_attn,  lr)
    _upd_mha(opt, layer.cross_attn, lr)
    _upd_an(opt, layer.add_norm_1, lr)
    _upd_an(opt, layer.add_norm_2, lr)
    _upd_an(opt, layer.add_norm_3, lr)
    _upd_ffn(opt, layer.ffn, lr)


# ──────────────────────────────────────────────────────────────────────────────
# training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(pairs, input_lang, output_lang,
          encoder, decoder, emb_enc, emb_dec,
          pos_enc_enc, pos_enc_dec, config):

    # ── number of CPU workers ──────────────────────────────────────────
    # Leave 1 core for the main (GPU) process.
    n_workers = max(1, mp.cpu_count() - 1)
    prefetch  = n_workers * 2    # batches to keep buffered

    print(f"[train] GPU: {GPU_AVAILABLE}  |  "
          f"CPU workers: {n_workers}  |  "
          f"Prefetch depth: {prefetch}")

    loader = DataLoader(
        pairs, input_lang, output_lang, config,
        num_workers=n_workers,
        prefetch=prefetch,
    )

    scheduler = WarmupScheduler(
        d_model      = config.d_model,
        warmup_steps = config.warmup_steps,
    )
    optimizer = AdamOptimizer(beta1=0.9, beta2=0.98, eps=1e-9)

    try:
        for epoch in tqdm.tqdm(range(config.epochs)):
            t0            = time.time()
            total_loss    = 0.0
            total_correct = 0
            total_tokens  = 0
            n_batches     = 0

            loader.shuffle()

            for batch_np in loader:
                # ── transfer batch from CPU RAM → GPU VRAM ────────────
                # to_gpu uses CuPy's pinned-memory path for max bandwidth
                src       = to_gpu(batch_np['src'])        # (B, S)  int32
                dec_input = to_gpu(batch_np['dec_input'])  # (B, T)  int32
                labels    = to_gpu(batch_np['labels'])     # (B, T)  int32
                src_mask  = to_gpu(batch_np['src_mask'])   # (B,1,1,S) bool
                tgt_mask  = to_gpu(batch_np['tgt_mask'])   # (B,1,T,T) bool

                # ── FORWARD ───────────────────────────────────────────
                input_emb  = pos_enc_enc.forward(
                    emb_enc.forward(src),   training=True
                )
                enc_output = encoder.forward(input_emb, src_mask, training=True)

                output_emb = pos_enc_dec.forward(
                    emb_dec.forward(dec_input), training=True
                )
                logits, _  = decoder.forward(
                    output_emb, enc_output, src_mask, tgt_mask, training=True
                )

                # ── LOSS ─────────────────────────────────────────────
                loss, n_correct, n_total = cross_entropy_loss(
                    logits, labels,
                    pad_id          = PAD_token,
                    label_smoothing = config.label_smoothing,
                )

                # ── BACKWARD ─────────────────────────────────────────
                grad_logits = cross_entropy_grad(
                    logits, labels,
                    pad_id          = PAD_token,
                    label_smoothing = config.label_smoothing,
                )

                lr = scheduler.step()

                # decoder backward
                d_output_emb, grad_enc = decoder.backward(grad_logits)
                optimizer.update(
                    decoder.output_projection,
                    _clip(decoder._grads['output_projection']),
                    lr,
                )
                for layer in decoder.layers:
                    _upd_dec_layer(optimizer, layer, lr)

                # decoder PE + embedding
                d_dec_raw = pos_enc_dec.backward(d_output_emb)
                emb_dec.backward(dec_input, d_dec_raw)
                optimizer.update(
                    emb_dec.embedding_matrix,
                    _clip(emb_dec.dembedding_matrix),
                    lr,
                )

                # encoder backward
                d_input_emb = encoder.backward(grad_enc)
                for layer in encoder.layers:
                    _upd_enc_layer(optimizer, layer, lr)

                # encoder PE + embedding
                d_enc_raw = pos_enc_enc.backward(d_input_emb)
                emb_enc.backward(src, d_enc_raw)
                optimizer.update(
                    emb_enc.embedding_matrix,
                    _clip(emb_enc.dembedding_matrix),
                    lr,
                )

                total_loss    += loss
                total_correct += n_correct
                total_tokens  += n_total
                n_batches     += 1

            # make sure all GPU kernels are done before timing
            sync()
            elapsed  = time.time() - t0
            avg_loss = total_loss / max(n_batches, 1)
            accuracy = total_correct / (total_tokens + 1e-8) * 100

            print(
                f"Epoch {epoch+1:3d}/{config.epochs} | "
                f"Loss: {avg_loss:.4f} | "
                f"Acc: {accuracy:.2f}% | "
                f"LR: {scheduler.current_lr():.6f} | "
                f"Tokens: {total_tokens} | "
                f"Time: {elapsed:.1f}s"
            )

    finally:
        # always shut down workers cleanly, even if training crashes
        loader.shutdown()