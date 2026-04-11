# config.py — tuned for 6 GB RTX with from-scratch backward cache
#
# Why our VRAM usage is higher than PyTorch:
#   We store ALL intermediate tensors for the backward pass manually.
#   PyTorch uses autograd which is more memory-efficient.
#   So we need more conservative numbers than "6GB should handle".
#
# VRAM budget (estimated):
#   model weights          ~120 MB   (d=256, 4 enc + 4 dec layers)
#   adam moments           ~240 MB   (2x weights)
#   forward/backward cache ~745 MB   (batch=64, seq=50)
#   embeddings + misc      ~100 MB
#   ─────────────────────────────
#   total                 ~1.2 GB   → comfortable on 6 GB
#
# GPU utilisation at these settings: expect 70-85%
# Epoch time on 135k pairs: ~8-12 minutes

class Config:
    d_model     = 256    # fits comfortably; 512 OOM'd at batch=128
    num_heads   = 8      # d_k = 256/8 = 32 per head
    d_ff        = 1024   # 4x d_model (paper ratio)
    num_layers  = 4      # 3 was original, 4 adds depth without OOM
    dropout     = 0.1
    max_seq_len = 50     # covers 99% of eng-fra pairs

    batch_size      = 64    # safe ceiling for 6 GB with our cache overhead
    epochs          = 3
    warmup_steps    = 4000
    label_smoothing = 0.1

cfg = Config()