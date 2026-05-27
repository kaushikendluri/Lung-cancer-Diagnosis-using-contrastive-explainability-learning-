"""Grad-CAM for 3D volumes.

Hooks the chosen convolutional layer of ``LungNet`` (default ``encoder.layer4``),
captures activations and gradients, and produces a class-discriminative 3D
heatmap upsampled to the input resolution.

Supports both **functional** mode (single-shot for inference) and **differentiable**
mode (returning a tensor with grad attached for the SaliencyConsistencyLoss).
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM3D:
    """3D class-activation map.

    Parameters
    ----------
    model: nn.Module
        Trained or training model exposing the ``gradcam_layer`` attribute
        (or a layer can be supplied via ``target_layer``).
    target_layer: nn.Module | None
        Override the gradcam-layer choice.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        if target_layer is None:
            target_layer = getattr(model, "gradcam_layer", None)
            if target_layer is None:
                raise ValueError("Model has no `gradcam_layer`; pass `target_layer` explicitly.")
        self.target_layer = target_layer

        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

        # Forward hook (always on)
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        # Full backward hook (newer API; falls back to register_backward_hook on older torch)
        try:
            self._bwd = target_layer.register_full_backward_hook(self._save_gradient)
        except AttributeError:  # very old torch
            self._bwd = target_layer.register_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp, output: torch.Tensor) -> None:
        self._activations = output

    def _save_gradient(self, _module: nn.Module, _gin, gout) -> None:
        self._gradients = gout[0]

    def close(self) -> None:
        self._fwd.remove()
        self._bwd.remove()

    # ----- main API -----
    def generate(
        self,
        x: torch.Tensor,
        target_class: int | torch.Tensor | None = None,
        differentiable: bool = False,
    ) -> tuple[torch.Tensor, int]:
        """Compute 3D Grad-CAM for input ``x`` (B, 1, D, H, W).

        If ``target_class`` is None, the model's argmax class is used.

        Returns
        -------
        cam: torch.Tensor of shape (B, D, H, W) in [0, 1]. If ``differentiable``
             is True, gradients flow through this tensor.
        used_class: int — the class index used for the CAM (first sample's).
        """
        self.model.eval() if not differentiable else self.model.train()
        # Keep autograd graph if differentiable
        prev_grad_state = torch.is_grad_enabled()
        torch.set_grad_enabled(True)
        try:
            x = x.requires_grad_(differentiable)
            out = self.model(x)
            logits = out["logits"] if isinstance(out, dict) else out
            if target_class is None:
                target_class = int(logits.argmax(dim=1)[0].item())
            elif isinstance(target_class, torch.Tensor):
                target_class = int(target_class.flatten()[0].item())

            score = logits[:, target_class].sum()
            self.model.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(
                score,
                self._activations,
                retain_graph=differentiable,
                create_graph=differentiable,
            )[0]

            # GAP over spatial dims → weight per channel
            weights = grads.mean(dim=(2, 3, 4), keepdim=True)
            cam = (weights * self._activations).sum(dim=1)  # (B, D', H', W')
            cam = F.relu(cam)

            # Upsample to input resolution
            cam = F.interpolate(cam.unsqueeze(1), size=x.shape[2:], mode="trilinear", align_corners=False).squeeze(1)

            # Normalize per-sample to [0, 1]
            cam_flat = cam.view(cam.size(0), -1)
            cam_min = cam_flat.min(dim=1, keepdim=True).values
            cam_max = cam_flat.max(dim=1, keepdim=True).values
            cam_flat = (cam_flat - cam_min) / (cam_max - cam_min + 1e-6)
            cam = cam_flat.view_as(cam)

            return (cam if differentiable else cam.detach()), int(target_class)
        finally:
            torch.set_grad_enabled(prev_grad_state)


def make_gradcam(model: nn.Module) -> GradCAM3D:
    """Convenience factory."""
    return GradCAM3D(model)
