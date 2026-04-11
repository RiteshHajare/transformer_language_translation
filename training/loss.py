# training/loss.py  (GPU-aware, fully vectorised — no Python for-loops)
from backend import xp


def softmax(x):
    x_max = xp.max(x, axis=-1, keepdims=True)
    e_x   = xp.exp(x - x_max)
    return e_x / xp.sum(e_x, axis=-1, keepdims=True)


def _make_soft_targets(targets, vocab_size, label_smoothing):
    """
    Scatter correct-class probability with one GPU op instead of nested loops.

    Old code (B*S Python iterations, GPU stalls completely):
        for b in range(B):
            for t in range(S):
                soft_targets[b, t, targets[b,t]] = 1 - label_smoothing

    New code (single vectorised scatter — stays on GPU):
        flat row indices + flat targets → one advanced-index write
    """
    B, S   = targets.shape
    V      = vocab_size
    smooth = label_smoothing / (V - 1)

    soft      = xp.full((B, S, V), smooth, dtype=xp.float32)
    row_idx   = xp.arange(B * S, dtype=xp.int32)
    flat_tgt  = targets.reshape(-1)

    soft_flat = soft.reshape(B * S, V)
    soft_flat[row_idx, flat_tgt] = xp.float32(1.0 - label_smoothing)
    return soft   # (B, S, V)


def cross_entropy_loss(logits, targets, pad_id=0, label_smoothing=0.1):
    B, S, V = logits.shape
    probs   = softmax(logits)
    soft    = _make_soft_targets(targets, V, label_smoothing)

    log_probs  = xp.log(xp.clip(probs, xp.float32(1e-10), xp.float32(1.0)))
    token_loss = -xp.sum(soft * log_probs, axis=-1)

    non_pad  = (targets != pad_id).astype(xp.float32)
    n_tokens = float(non_pad.sum())
    loss     = float((token_loss * non_pad).sum()) / (n_tokens + 1e-8)

    predicted = xp.argmax(probs, axis=-1)
    n_correct = int(((predicted == targets) * non_pad).sum())
    return loss, n_correct, int(n_tokens)


def cross_entropy_grad(logits, targets, pad_id=0, label_smoothing=0.1):
    B, S, V  = logits.shape
    probs    = softmax(logits)
    soft     = _make_soft_targets(targets, V, label_smoothing)
    non_pad  = (targets != pad_id).astype(xp.float32)
    n_tokens = non_pad.sum()
    grad     = (probs - soft) * non_pad[:, :, xp.newaxis]
    grad    /= (n_tokens + xp.float32(1e-8))
    return grad