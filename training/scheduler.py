# training/scheduler.py

import math


class WarmupScheduler:
    """
    Learning rate schedule from the paper — section 5.3.
    lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))

    Two phases:
      1. Warmup (step < warmup_steps): lr increases linearly
      2. Decay  (step > warmup_steps): lr decays as 1/sqrt(step)

    Peak learning rate occurs exactly at step = warmup_steps.
    """

    def __init__(self, d_model, warmup_steps=4000):
        self.d_model      = d_model
        self.warmup_steps = warmup_steps
        self.step_num     = 0

    def step(self):
        """Call once per batch. Returns current learning rate."""
        self.step_num += 1
        return self._compute_lr(self.step_num)

    def _compute_lr(self, step):
        return (self.d_model ** -0.5) * min(
            step ** -0.5,
            step * (self.warmup_steps ** -1.5)
        )

    def current_lr(self):
        return self._compute_lr(self.step_num)