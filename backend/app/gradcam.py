"""
Grad-CAM — Section 3.7 of the dissertation (model interpretability /
localisation accuracy). Produces a normalised attention heatmap showing
which image regions most influenced the predicted class.
"""

from __future__ import annotations

import io
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """Gradient-weighted Class Activation Mapping for CNN-based models."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks: List = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def fwd(module, inp, out):
            self._activations = out.detach()

        def bwd(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(fwd))
        self._hooks.append(self.target_layer.register_full_backward_hook(bwd))

    def generate(
        self, input_tensor: torch.Tensor, class_idx: int, out_size: int = 224
    ):
        """
        Run a forward+backward pass and return (cam, model_output).
        Returning model_output lets callers avoid a second, redundant
        forward pass just to read off the class probabilities.
        """
        self.model.zero_grad()
        output = self.model(input_tensor)
        output[:, class_idx].sum().backward()
        weights = self._gradients.mean(dim=[2, 3], keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = cv2.resize(cam, (out_size, out_size))
        return cam, output

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()


def overlay_heatmap_png(base_rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.40) -> bytes:
    """Overlay a Grad-CAM heatmap on the base image and return PNG bytes."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    base = cv2.resize(base_rgb_uint8, (cam.shape[1], cam.shape[0]))
    overlay = (alpha * heatmap + (1 - alpha) * base).astype(np.uint8)
    pil_img = Image.fromarray(overlay)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()
