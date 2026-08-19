"""Exponential Moving Average for model weights."""
import torch
import torch.nn as nn
from copy import deepcopy


class EMA:
    """
    Exponential Moving Average of model weights.
    Improves generalization and stability.

    Usage:
        ema = EMA(model, decay=0.999)
        ema.update()  # After each training step
        ema.apply()   # Use averaged weights for evaluation
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, device: str = "cuda"):
        self.model = model
        self.decay = decay
        self.device = device

        # Create shadow model
        self.shadow_model = deepcopy(model)
        self.shadow_model.to(device)

        # Disable gradient for shadow model
        for param in self.shadow_model.parameters():
            param.requires_grad = False

        print(f"✅ EMA initialized (decay={decay})")

    def update(self):
        """Update shadow model with exponential moving average."""
        with torch.no_grad():
            for shadow_param, model_param in zip(
                    self.shadow_model.parameters(),
                    self.model.parameters()
            ):
                # EMA update: shadow = decay * shadow + (1 - decay) * model
                shadow_param.data.mul_(self.decay).add_(
                    model_param.data, alpha=(1 - self.decay)
                )

    def apply(self):
        """Apply shadow model weights to main model (for evaluation)."""
        with torch.no_grad():
            for shadow_param, model_param in zip(
                    self.shadow_model.parameters(),
                    self.model.parameters()
            ):
                model_param.data.copy_(shadow_param.data)

    def restore(self):
        """Restore main model from shadow model."""
        with torch.no_grad():
            for model_param, shadow_param in zip(
                    self.model.parameters(),
                    self.shadow_model.parameters()
            ):
                model_param.data.copy_(shadow_param.data)

    def state_dict(self):
        return {
            'shadow_model': self.shadow_model.state_dict(),
            'decay': self.decay,
        }

    def load_state_dict(self, state_dict):
        self.shadow_model.load_state_dict(state_dict['shadow_model'])
        self.decay = state_dict['decay']