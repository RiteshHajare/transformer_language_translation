# config.py
from backend import GPU_AVAILABLE

class Config:
    # Model
    d_model     = 256
    num_heads   = 8
    num_layers  = 3
    d_ff        = 512
    dropout     = 0.1
    max_seq_len = 128

    # Data
    src_lang    = "en"
    tgt_lang    = "de"
    vocab_size  = 8000      # shared BPE vocabulary
    batch_size  = 32

    # Training
    epochs      = 250
    warmup_steps = 4000
    label_smoothing = 0.1

    # Hardware
    gpu_available = GPU_AVAILABLE

cfg = Config()
