from __future__ import annotations

import math

from torch.optim.lr_scheduler import LambdaLR


def cosine_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int) -> LambdaLR:
    warmup = max(0, int(num_warmup_steps))
    total = max(1, int(num_training_steps))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup:
            return float(current_step) / float(max(1, warmup))
        if current_step >= total:
            return 0.0
        progress = float(current_step - warmup) / float(max(1, total - warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)
