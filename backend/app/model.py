"""
Model architecture for the demo inference service.

Mirrors Section 3.5 of the dissertation (Mautsa, H240798C):
  - Base model: ResNet50 (He et al., 2016), ImageNet-pretrained.
  - Attention-Guided Feature Extraction (Section 3.5.3): Squeeze-and-Excitation
    (SE) blocks (Hu et al., 2018) inserted after every residual block.
  - Classification head (Section 3.5.2): Dropout(0.4) -> Linear -> Sigmoid,
    multi-label output over the 14 ChestX-ray8 findings.

IMPORTANT — scope of this demo:
This app wires up ONE of the four base models described in the dissertation
(ResNet50+SE) end-to-end as a runnable system. The backbone carries genuine
ImageNet weights; the classification head is randomly initialised because no
trained checkpoint exists yet. Predictions are therefore NOT clinically
meaningful — see the DEMO_MODE handling below and in main.py. To use a real
trained model, drop a checkpoint at MODEL_WEIGHTS_PATH matching this
architecture's state_dict and the head will be loaded automatically and
demo mode disabled.
"""

from __future__ import annotations

import logging
import os
from typing import List, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv_models

log = logging.getLogger("pneumonia_app.model")

# ── Section 3.3 / CFG["labels"] — ChestX-ray8 finding labels ────────────────
LABELS: List[str] = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
    "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]
NUM_CLASSES = len(LABELS)
PNEUMONIA_INDEX = LABELS.index("Pneumonia")

# ── Section 3.4 — preprocessing / normalisation constants ───────────────────
CNN_IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
GAUSS_KSIZE = (3, 3)
GAUSS_SIGMA = 0.5

DROPOUT = 0.4
DEFAULT_WEIGHTS_PATH = "/app/weights/resnet50_se_best.pt"
LOCAL_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model-weights", "resnet50_se_best.pt")

MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", DEFAULT_WEIGHTS_PATH)


class SEBlock(nn.Module):
    """Channel-wise attention (Hu et al., 2018) — Section 3.5.3."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


class ClassificationHead(nn.Module):
    """Dropout -> Linear -> Sigmoid, Section 3.5.2."""

    def __init__(self, in_features: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.mean(dim=[2, 3])
        x = self.drop(x)
        return torch.sigmoid(self.fc(x))


class ResNet50SEModel(nn.Module):
    """ResNet50 with SE blocks inserted after each residual block (Section 3.5.1 / 3.5.3)."""

    def __init__(self) -> None:
        super().__init__()
        backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2)

        for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
            layer = getattr(backbone, layer_name)
            for block in layer:
                channels = block.conv3.out_channels
                block.se = SEBlock(channels)
                _orig_fwd = block.forward

                def _make_fwd(orig, se_block):
                    def _fwd(x):
                        return se_block(orig(x))
                    return _fwd

                block.forward = _make_fwd(_orig_fwd, block.se)

        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = ClassificationHead(in_features, NUM_CLASSES, DROPOUT)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def build_model(device: str) -> Tuple[nn.Module, bool]:
    """
    Build the ResNet50+SE model. Loads a trained checkpoint from
    MODEL_WEIGHTS_PATH if present; otherwise runs with an ImageNet-only
    backbone and a randomly-initialised head ("demo mode").

    Returns (model, is_demo_mode).
    """
    model = ResNet50SEModel()
    is_demo = True

    # Try configured path first, then fallback to local project path if not found
    target_path = MODEL_WEIGHTS_PATH
    if not os.path.isfile(target_path) and os.path.isfile(LOCAL_WEIGHTS_PATH):
        target_path = LOCAL_WEIGHTS_PATH

    if os.path.isfile(target_path):
        try:
            state_dict = torch.load(target_path, map_location=device)
            model.load_state_dict(state_dict)
            is_demo = False
            log.info("Loaded trained checkpoint from %s", target_path)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Found checkpoint at %s but failed to load it (%s). "
                "Falling back to demo mode.", target_path, exc,
            )
    else:
        log.warning(
            "No trained checkpoint found at %s. Running in DEMO MODE: "
            "the classification head is randomly initialised and outputs "
            "are not clinically meaningful.", target_path,
        )

    model.to(device)
    model.eval()
    return model, is_demo
