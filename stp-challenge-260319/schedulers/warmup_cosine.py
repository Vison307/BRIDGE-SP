"""Warmup cosine annealing learning rate scheduler."""
import numpy as np
import torch
from schedulers.registry import register


@register("WarmupCosineAnnealingLR")
class WarmupCosineAnnealingLR(torch.optim.lr_scheduler._LRScheduler):
    """Learning rate scheduler with warmup and cosine annealing."""
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        max_steps: int,
        max_lr: float,
        min_lr: float = 0.0,
    ):
        """
        Initialize warmup cosine annealing scheduler.
        
        Args:
            optimizer: Optimizer instance
            warmup_steps: Number of warmup steps
            max_steps: Maximum number of steps
            max_lr: Maximum learning rate
            min_lr: Minimum learning rate
        """
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        super().__init__(optimizer)
    
    def get_lr(self):
        """Compute learning rate for current step."""
        lrs = []
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            scale = base_lr / self.max_lr if self.max_lr > 0 else 1.0
            if self.last_epoch < self.warmup_steps:
                lr = base_lr * ((self.last_epoch + 1) / self.warmup_steps)
            else:
                progress = (self.last_epoch - self.warmup_steps) / (self.max_steps - self.warmup_steps)
                max_group_lr = base_lr
                min_group_lr = self.min_lr * scale
                lr = min_group_lr + (max_group_lr - min_group_lr) * 0.5 * (1 + np.cos(np.pi * progress))
            lrs.append(lr)
        return lrs

