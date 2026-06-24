"""
Dataset loader for the Kaggle "Chest X-Ray Images (Pneumonia)" dataset.

Expected directory layout (this is the dataset's standard, unmodified
structure — see https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia):

    <root>/
        train/
            NORMAL/      *.jpeg
            PNEUMONIA/   *.jpeg
        val/
            NORMAL/
            PNEUMONIA/
        test/
            NORMAL/
            PNEUMONIA/

SCOPE NOTE — read this before training:
-----------------------------------------------------------------------------
The dissertation (Mautsa, H240798C, Section 3.5.2) specifies a 14-class
multi-label classification head over the ChestX-ray8 findings, and the
model architecture in app/model.py is left UNCHANGED to match that spec
exactly (Linear(2048 -> 14) + sigmoid).

This dataset, however, is binary and single-label: every image is either
NORMAL or PNEUMONIA, with no information about the other 13 ChestX-ray8
findings (Cardiomegaly, Effusion, Mass, etc.). To train the unmodified
14-class head on this data, each example's label vector is constructed as:

    - NORMAL    -> all 14 entries = 0
    - PNEUMONIA -> entry at PNEUMONIA_INDEX = 1, all other 13 entries = 0

This means the other 13 output channels will be trained towards 0 for
EVERY example, since this dataset can never supply a positive label for
them. After training, only the Pneumonia channel will carry a meaningful,
learned signal; the remaining 13 channels are not validated against real
ChestX-ray8 data and should not be interpreted as the model having learnt
to detect those findings. This is an intentional, accepted limitation of
training the dissertation's architecture on this dataset, not a bug.
-----------------------------------------------------------------------------
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from app.model import NUM_CLASSES, PNEUMONIA_INDEX
from app.preprocessing import preprocess_image

VALID_EXTENSIONS = {".jpeg", ".jpg", ".png"}
FOLDER_TO_LABEL = {"NORMAL": 0, "PNEUMONIA": 1}


class ChestXrayBinaryDataset(Dataset):
    """
    Loads the Kaggle binary chest X-ray dataset and returns
    (image_tensor, label_vector) pairs, where label_vector is a length-14
    float vector matching the dissertation's ChestX-ray8 label space
    (only the Pneumonia index can ever be 1 — see module docstring).
    """

    def __init__(self, split_dir: str | Path) -> None:
        self.split_dir = Path(split_dir)
        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split directory not found: {self.split_dir}. "
                f"Expected subfolders 'NORMAL' and 'PNEUMONIA' inside it."
            )

        self.samples: List[Tuple[Path, int]] = []
        for folder_name, binary_label in FOLDER_TO_LABEL.items():
            class_dir = self.split_dir / folder_name
            if not class_dir.is_dir():
                raise FileNotFoundError(
                    f"Expected class folder not found: {class_dir}"
                )
            for fname in sorted(os.listdir(class_dir)):
                if Path(fname).suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append((class_dir / fname, binary_label))

        if not self.samples:
            raise RuntimeError(
                f"No images found under {self.split_dir} "
                f"(looked for {sorted(VALID_EXTENSIONS)} files in NORMAL/ and PNEUMONIA/)."
            )

        n_normal = sum(1 for _, lbl in self.samples if lbl == 0)
        n_pneumonia = sum(1 for _, lbl in self.samples if lbl == 1)
        self.n_normal = n_normal
        self.n_pneumonia = n_pneumonia

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, binary_label = self.samples[idx]
        with open(path, "rb") as f:
            image_bytes = f.read()

        try:
            tensor = preprocess_image(image_bytes)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to preprocess {path}: {exc}") from exc

        label_vec = np.zeros(NUM_CLASSES, dtype=np.float32)
        if binary_label == 1:
            label_vec[PNEUMONIA_INDEX] = 1.0

        return tensor, torch.from_numpy(label_vec)

    def class_counts(self) -> dict:
        return {"NORMAL": self.n_normal, "PNEUMONIA": self.n_pneumonia}
