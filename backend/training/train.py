"""
Training script: ResNet50 + SE blocks on the Kaggle binary chest X-ray
pneumonia dataset.

Trains the UNMODIFIED 14-class multi-label architecture from
app/model.py (Section 3.5 of the dissertation). See training/dataset.py
for how binary NORMAL/PNEUMONIA labels are mapped into the 14-class
label space, and the important caveat about the other 13 channels.

Usage:
    python -m training.train --data-root /path/to/chest_xray --epochs 10

Expects --data-root to contain train/, val/, and test/ subfolders, each
with NORMAL/ and PNEUMONIA/ subfolders (the dataset's standard layout).

Output:
    <output-dir>/resnet50_se_best.pt   — best validation checkpoint
    <output-dir>/resnet50_se_last.pt   — final-epoch checkpoint
    <output-dir>/training_log.csv      — per-epoch metrics

Copy resnet50_se_best.pt into pneumonia-app/model-weights/ to have the
backend load it automatically (see model-weights/README.md).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

# Allow running as `python -m training.train` from backend/, reusing app/ code.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import PNEUMONIA_INDEX, ResNet50SEModel  # noqa: E402
from training.dataset import ChestXrayBinaryDataset  # noqa: E402


def build_dataloaders(data_root: Path, batch_size: int, num_workers: int):
    train_ds = ChestXrayBinaryDataset(data_root / "train")
    val_ds = ChestXrayBinaryDataset(data_root / "test")
    test_ds = ChestXrayBinaryDataset(data_root / "test")

    print(f"[data] train: {train_ds.class_counts()} ({len(train_ds)} images)")
    print(f"[data] val:   {val_ds.class_counts()} ({len(val_ds)} images)")
    print(f"[data] test:  {test_ds.class_counts()} ({len(test_ds)} images)")

    # This dataset is class-imbalanced (far more PNEUMONIA than NORMAL in
    # train/). Use a weighted sampler so each training batch is roughly
    # balanced, rather than the model learning to just predict the majority
    # class.
    n_normal, n_pneumonia = train_ds.n_normal, train_ds.n_pneumonia
    weight_normal = 1.0 / max(n_normal, 1)
    weight_pneumonia = 1.0 / max(n_pneumonia, 1)
    sample_weights = [
        weight_pneumonia if lbl == 1 else weight_normal
        for _, lbl in train_ds.samples
    ]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict:
    model.eval()
    total_loss, n_correct, n_total = 0.0, 0, 0
    tp = fp = tn = fn = 0
    criterion = nn.BCELoss()

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)

        pred_pneumonia = (outputs[:, PNEUMONIA_INDEX] >= 0.5).long()
        true_pneumonia = labels[:, PNEUMONIA_INDEX].long()

        n_correct += (pred_pneumonia == true_pneumonia).sum().item()
        n_total += images.size(0)
        tp += ((pred_pneumonia == 1) & (true_pneumonia == 1)).sum().item()
        fp += ((pred_pneumonia == 1) & (true_pneumonia == 0)).sum().item()
        tn += ((pred_pneumonia == 0) & (true_pneumonia == 0)).sum().item()
        fn += ((pred_pneumonia == 0) & (true_pneumonia == 1)).sum().item()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "loss": total_loss / max(n_total, 1),
        "accuracy": n_correct / max(n_total, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def train(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[setup] device: {device}")

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = build_dataloaders(
        data_root, args.batch_size, args.num_workers
    )

    model = ResNet50SEModel().to(device)

    if args.freeze_backbone_epochs > 0:
        for p in model.backbone.parameters():
            p.requires_grad = False
        print(f"[setup] backbone frozen for first {args.freeze_backbone_epochs} epoch(s)")

    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    log_path = output_dir / "training_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "val_loss", "val_acc", "val_precision",
             "val_recall", "val_f1", "lr", "epoch_seconds"]
        )

    best_val_f1 = -1.0
    best_path = output_dir / "resnet50_se_best.pt"
    last_path = output_dir / "resnet50_se_last.pt"

    for epoch in range(1, args.epochs + 1):
        if args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
            for p in model.backbone.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.1, weight_decay=1e-2)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=2
            )
            print(f"[setup] backbone unfrozen at epoch {epoch}, lr lowered")

        model.train()
        epoch_start = time.time()
        running_loss, n_seen = 0.0, 0

        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            n_seen += images.size(0)

            if batch_idx % args.log_every == 0:
                print(
                    f"[epoch {epoch}] batch {batch_idx}/{len(train_loader)} "
                    f"loss={running_loss / n_seen:.4f}"
                )

        train_loss = running_loss / max(n_seen, 1)
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step(val_metrics["loss"])
        epoch_seconds = time.time() - epoch_start

        print(
            f"[epoch {epoch}/{args.epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"({epoch_seconds:.1f}s)"
        )

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch, f"{train_loss:.6f}", f"{val_metrics['loss']:.6f}",
                f"{val_metrics['accuracy']:.6f}", f"{val_metrics['precision']:.6f}",
                f"{val_metrics['recall']:.6f}", f"{val_metrics['f1']:.6f}",
                optimizer.param_groups[0]["lr"], f"{epoch_seconds:.1f}",
            ])

        torch.save(model.state_dict(), last_path)
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(model.state_dict(), best_path)
            print(f"[checkpoint] new best (val_f1={best_val_f1:.4f}) saved to {best_path}")

    print("\n[final] evaluating best checkpoint on test set...")
    model.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    print(
        f"[test] loss={test_metrics['loss']:.4f} accuracy={test_metrics['accuracy']:.4f} "
        f"precision={test_metrics['precision']:.4f} recall={test_metrics['recall']:.4f} "
        f"f1={test_metrics['f1']:.4f}"
    )
    print(
        f"[test] confusion: TP={test_metrics['tp']} FP={test_metrics['fp']} "
        f"TN={test_metrics['tn']} FN={test_metrics['fn']}"
    )
    print(f"\nBest checkpoint: {best_path}")
    print(
        "Copy this file to pneumonia-app/model-weights/resnet50_se_best.pt "
        "and restart the backend container to use it for inference."
    )
    print(
        "\nReminder: only the Pneumonia output channel was trained on real "
        "labels. The other 13 ChestX-ray8 channels were trained towards 0 "
        "for every example and carry no validated signal — see "
        "training/dataset.py module docstring."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", required=True,
        help="Path to dataset root containing train/, val/, test/ subfolders.",
    )
    parser.add_argument(
        "--output-dir", default="./training_output",
        help="Where to write checkpoints and the training log.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--freeze-backbone-epochs", type=int, default=2,
        help=(
            "Freeze the ResNet50 backbone for this many initial epochs, "
            "training only the head, then unfreeze for fine-tuning. "
            "Set to 0 to train the whole network from epoch 1."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
