"""Fail before an optimizer can persist nonfinite losses or gradients."""
from functools import partial

import torch


def require_finite_loss(loss: torch.Tensor) -> None:
    if not bool(torch.isfinite(loss.detach()).all().item()):
        raise FloatingPointError("Nonfinite outer training loss; refusing optimizer update")


def _check_gradient(gradient: torch.Tensor, *, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(gradient.detach()).all().item()):
        raise FloatingPointError(f"Nonfinite outer gradient before optimizer/ZeRO reduction: {name}")
    return gradient


def install_finite_gradient_checks(model: torch.nn.Module):
    """Register BEFORE DeepSpeed prepares/partitions the model.

    Checking parameter.grad after Trainer.training_step is too late with ZeRO:
    it may have already stepped or cleared the local gradients. Hooks see each
    trainable tensor's gradient during backward without modifying its value.
    """
    return [parameter.register_hook(partial(_check_gradient, name=name))
            for name, parameter in model.named_parameters() if parameter.requires_grad]
