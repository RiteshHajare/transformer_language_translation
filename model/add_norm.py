# model/add_norm.py  (GPU-aware)

from backend import xp


class LayerNorm:
    def __init__(self, d_model, eps=1e-6):
        self.eps     = eps
        self.d_model = d_model
        self.gamma   = xp.ones(d_model,  dtype=xp.float32)
        self.beta    = xp.zeros(d_model, dtype=xp.float32)
        self._cache  = {}
        self._grads  = {}

    def forward(self, x):
        mean   = xp.mean(x, axis=-1, keepdims=True)
        std    = xp.std( x, axis=-1, keepdims=True)
        x_norm = (x - mean) / (std + self.eps)
        self._cache = {'x_norm': x_norm, 'std': std}
        return self.gamma * x_norm + self.beta

    def backward(self, d_out):
        x_norm = self._cache['x_norm']
        std    = self._cache['std']
        N      = d_out.shape[-1]

        d_gamma = xp.sum(d_out * x_norm, axis=(0, 1))
        d_beta  = xp.sum(d_out,          axis=(0, 1))
        self._grads = {'gamma': d_gamma, 'beta': d_beta}

        d_x_norm = d_out * self.gamma
        d_x = (1.0 / (N * (std + self.eps))) * (
            N * d_x_norm
            - xp.sum(d_x_norm, axis=-1, keepdims=True)
            - x_norm * xp.sum(d_x_norm * x_norm, axis=-1, keepdims=True)
        )
        return d_x


class AddAndNorm:
    def __init__(self, d_model):
        self.norm = LayerNorm(d_model)

    def forward(self, x, sublayer_output):
        return self.norm.forward(x + sublayer_output)

    def backward(self, d_out):
        d_sum = self.norm.backward(d_out)
        return d_sum, d_sum   # residual + sublayer both get same grad