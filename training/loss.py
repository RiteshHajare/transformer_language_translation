# training/loss.py

import numpy as np


def softmax(x):
    """Numerically stable softmax along last axis."""
    x_max = np.max(x, axis=-1, keepdims=True)
    e_x   = np.exp(x - x_max)
    return e_x / np.sum(e_x, axis=-1, keepdims=True)


def cross_entropy_loss(logits, targets, pad_id=0, label_smoothing=0.1):
    """
    Cross-entropy loss with label smoothing and PAD masking.

    Args:
        logits         : (batch, tgt_seq_len, vocab_size) — raw model output
        targets        : (batch, tgt_seq_len)             — ground truth token ids
        pad_id         : int — PAD token id, these positions excluded from loss
        label_smoothing: float — 0.0 = hard targets, 0.1 = paper default

    Returns:
        loss   : scalar float — mean loss over non-PAD positions
        n_correct: int — number of correctly predicted tokens (for accuracy)
    """
    batch, seq_len, vocab_size = logits.shape

    # ── STEP 1: convert logits to probabilities ──
    probs = softmax(logits)                          # (batch, seq_len, vocab_size)

    # ── STEP 2: build soft target distribution ──
    # without smoothing: one-hot — correct token=1.0, all others=0.0
    # with smoothing:    correct token=(1-ε), all others=ε/(vocab_size-1)
    # ε = label_smoothing = 0.1
    smooth_val = label_smoothing / (vocab_size - 1)  # spread to other tokens

    # start with smooth_val everywhere
    soft_targets = np.full(
        (batch, seq_len, vocab_size),
        fill_value=smooth_val,
        dtype=np.float32
    )
    # set correct token position to (1 - label_smoothing)
    # targets: (batch, seq_len) — each value is the correct token id
    for b in range(batch):
        for t in range(seq_len):
            correct_id = targets[b, t]
            soft_targets[b, t, correct_id] = 1.0 - label_smoothing

    # ── STEP 3: compute cross-entropy ──
    # H(p, q) = -sum(p * log(q))
    # p = soft_targets, q = probs
    # clip probs to prevent log(0)
    log_probs = np.log(np.clip(probs, 1e-10, 1.0))  # (batch, seq_len, vocab_size)
    token_loss = -np.sum(soft_targets * log_probs, axis=-1)
    # token_loss shape: (batch, seq_len) — one loss value per token position

    # ── STEP 4: mask out PAD positions ──
    # PAD tokens are not real — their loss should not count
    non_pad_mask = (targets != pad_id).astype(np.float32)  # 1=real, 0=PAD
    masked_loss  = token_loss * non_pad_mask                # zero out PAD losses

    # ── STEP 5: mean over non-PAD tokens only ──
    n_tokens = non_pad_mask.sum()
    loss = masked_loss.sum() / (n_tokens + 1e-8)

    # ── STEP 6: count correct predictions (for accuracy tracking) ──
    predicted_ids = np.argmax(probs, axis=-1)               # (batch, seq_len)
    correct_mask  = (predicted_ids == targets) * non_pad_mask
    n_correct     = int(correct_mask.sum())
    n_total       = int(n_tokens)

    return loss, n_correct, n_total


def cross_entropy_grad(logits, targets, pad_id=0, label_smoothing=0.1):
    """
    Gradient of cross-entropy loss w.r.t. logits.
    This is what backpropagation needs to update weights.

    The gradient of softmax cross-entropy w.r.t. logits has a clean form:
      dL/d_logits = (probs - soft_targets) / n_tokens

    Args:
        logits  : (batch, tgt_seq_len, vocab_size)
        targets : (batch, tgt_seq_len)

    Returns:
        grad: (batch, tgt_seq_len, vocab_size) — same shape as logits
    """
    batch, seq_len, vocab_size = logits.shape

    probs = softmax(logits)

    smooth_val   = label_smoothing / (vocab_size - 1)
    soft_targets = np.full_like(probs, fill_value=smooth_val)
    for b in range(batch):
        for t in range(seq_len):
            soft_targets[b, t, targets[b, t]] = 1.0 - label_smoothing

    non_pad_mask = (targets != pad_id).astype(np.float32)   # (batch, seq_len)
    n_tokens     = non_pad_mask.sum()

    # gradient: probs - soft_targets
    grad = probs - soft_targets                              # (batch, seq_len, vocab_size)

    # zero out PAD positions — they don't contribute to loss
    grad *= non_pad_mask[:, :, np.newaxis]

    # normalize by number of real tokens
    grad /= (n_tokens + 1e-8)

    return grad