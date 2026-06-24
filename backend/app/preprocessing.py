"""
Preprocessing pipeline — Section 3.4 of the dissertation.

Three-stage pipeline applied to every incoming chest X-ray before it is
fed to the model:
  1. Gaussian denoising
  2. CLAHE contrast enhancement
  3. Morphological opening to suppress non-pulmonary artefacts

Followed by resize + ImageNet normalisation for the CNN input tensor.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from app.model import (
    CLAHE_CLIP,
    CLAHE_GRID,
    CNN_IMG_SIZE,
    GAUSS_KSIZE,
    GAUSS_SIGMA,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

_clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID)

_tensor_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((CNN_IMG_SIZE, CNN_IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def _load_grayscale(image_bytes: bytes) -> np.ndarray:
    """Decode arbitrary upload bytes (PNG/JPEG/etc.) into a grayscale array."""
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("L")
    return np.array(pil_img)


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Apply the Section 3.4 pipeline and return a normalised CHW tensor
    (unbatched), ready to be stacked into a batch dimension.
    """
    img = _load_grayscale(image_bytes)

    # Stage 1 — Gaussian denoising
    img = cv2.GaussianBlur(img, GAUSS_KSIZE, GAUSS_SIGMA)

    # Stage 2 — CLAHE enhancement
    img = _clahe.apply(img)

    # Stage 3 — Morphological artefact suppression
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bg = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    img = cv2.subtract(img, bg // 4)

    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)  # HxWx3
    tensor = _tensor_transform(rgb)
    return tensor


def preprocessed_preview_png(image_bytes: bytes) -> bytes:
    """Return the post-pipeline (pre-normalisation) image as PNG bytes, for display."""
    img = _load_grayscale(image_bytes)
    img = cv2.GaussianBlur(img, GAUSS_KSIZE, GAUSS_SIGMA)
    img = _clahe.apply(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bg = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
    img = cv2.subtract(img, bg // 4)
    success, buf = cv2.imencode(".png", img)
    if not success:
        raise RuntimeError("Failed to encode preview image")
    return buf.tobytes()
