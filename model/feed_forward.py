# model/feed_forward.py  (GPU-aware)

from backend import xp


class FeedForward:
    def __init__(self, d_model, d_ff, dropout=0.1):
        self.d_model = d_model
        self.d_ff    = d_ff
        self.dropout = dropout

        scale1 = xp.sqrt(xp.float32(2.0 / d_model))
        scale2 = xp.sqrt(xp.float32(2.0 / d_ff))

        self.W1 = xp.random.randn(d_model, d_ff  ).astype(xp.float32) * scale1
        self.b1 = xp.zeros(d_ff,   dtype=xp.float32)
        self.W2 = xp.random.randn(d_ff,   d_model).astype(xp.float32) * scale2
        self.b2 = xp.zeros(d_model, dtype=xp.float32)

        self._cache = {}
        self._grads = {}

    def forward(self, x, training=True):
        out1     = xp.matmul(x, self.W1) + self.b1      # (B, S, d_ff)
        relu_out = xp.maximum(xp.float32(0), out1)      # ReLU

        dropout_mask = None
        if training and self.dropout > 0.0:
            keep         = 1.0 - self.dropout
            # xp.random.binomial works in both numpy and cupy
            dropout_mask = xp.random.binomial(
                1, keep, size=relu_out.shape
            ).astype(xp.float32)
            relu_out = relu_out * dropout_mask / keep

        out = xp.matmul(relu_out, self.W2) + self.b2    # (B, S, d_model)

        self._cache = {
            'x': x, 'out1': out1,
            'relu_out': relu_out, 'dropout_mask': dropout_mask,
        }
        return out

    def backward(self, d_out):
        c = self._cache

        d_W2       = xp.einsum('bsi,bsj->ij', c['relu_out'], d_out)
        d_b2       = d_out.sum(axis=(0, 1))
        d_relu_out = xp.matmul(d_out, self.W2.T)

        if c['dropout_mask'] is not None:
            d_relu_out = d_relu_out * c['dropout_mask'] / (1.0 - self.dropout)

        d_out1 = d_relu_out * (c['out1'] > 0)           # ReLU gate

        d_W1 = xp.einsum('bsi,bsj->ij', c['x'], d_out1)
        d_b1 = d_out1.sum(axis=(0, 1))
        d_x  = xp.matmul(d_out1, self.W1.T)

        self._grads = {'W1': d_W1, 'b1': d_b1, 'W2': d_W2, 'b2': d_b2}
        return d_x