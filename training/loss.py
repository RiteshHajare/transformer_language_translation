# training/loss.py  (GPU-aware)

from backend import xp


def softmax(x):
    x_max = xp.max(x, axis=-1, keepdims=True)
    e_x   = xp.exp(x - x_max)
    return e_x / xp.sum(e_x, axis=-1, keepdims=True)


def cross_entropy_loss(logits, targets, pad_id=0, label_smoothing=0.1):
    """All tensors on GPU (CuPy arrays). Returns Python float + ints."""
    B, S, V = logits.shape
    probs   = softmax(logits)

    smooth_val  = label_smoothing / (V - 1)
    soft_targets = xp.full((B, S, V), smooth_val, dtype=xp.float32)
    for b in range(B):
        for t in range(S):
            soft_targets[b, t, targets[b, t]] = 1.0 - label_smoothing

    log_probs   = xp.log(xp.clip(probs, 1e-10, 1.0))
    token_loss  = -xp.sum(soft_targets * log_probs, axis=-1)

    non_pad     = (targets != pad_id).astype(xp.float32)
    n_tokens    = float(non_pad.sum())
    loss        = float((token_loss * non_pad).sum()) / (n_tokens + 1e-8)

    predicted   = xp.argmax(probs, axis=-1)
    n_correct   = int(((predicted == targets) * non_pad).sum())
    return loss, n_correct, int(n_tokens)


def cross_entropy_grad(logits, targets, pad_id=0, label_smoothing=0.1):
    B, S, V     = logits.shape
    probs       = softmax(logits)
    smooth_val  = label_smoothing / (V - 1)
    soft_targets = xp.full_like(probs, smooth_val)
    for b in range(B):
        for t in range(S):
            soft_targets[b, t, targets[b, t]] = 1.0 - label_smoothing

    non_pad  = (targets != pad_id).astype(xp.float32)
    n_tokens = non_pad.sum()
    grad     = (probs - soft_targets) * non_pad[:, :, xp.newaxis]
    grad    /= (n_tokens + 1e-8)
    return grad