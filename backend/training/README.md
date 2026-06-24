# Training — ResNet50+SE on the Kaggle binary pneumonia dataset

This trains the **unmodified** 14-class architecture from `app/model.py`
(Section 3.5 of the dissertation) on the Kaggle "Chest X-Ray Images
(Pneumonia)" dataset, which is binary (NORMAL / PNEUMONIA) rather than
the dissertation's intended multi-label ChestX-ray8 source.

**Read `dataset.py`'s module docstring before training** — it explains
exactly how binary labels are mapped into the 14-class label space, and
why only the Pneumonia output channel ends up trained on real signal.
This is a deliberate, accepted scope decision, not an oversight, but it
means the other 13 channels should not be reported as validated findings.

## Setup

```bash
cd backend
pip install -r requirements.txt
```

Your dataset folder must look like this (the Kaggle download's standard,
unmodified layout):

```
chest_xray/
├── train/
│   ├── NORMAL/      *.jpeg
│   └── PNEUMONIA/   *.jpeg
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Run training

```bash
python -m training.train \
    --data-root /path/to/chest_xray \
    --output-dir ./training_output \
    --epochs 10 \
    --batch-size 16
```

GPU is strongly recommended (`torch.cuda.is_available()` is auto-detected
— no flag needed). On CPU this will be slow; ResNet50 over a few thousand
224×224 images per epoch is a meaningfully heavy training job.

Useful flags:

| Flag                        | Default | Notes                                                        |
|------------------------------|---------|----------------------------------------------------------------|
| `--epochs`                  | 10      | Total training epochs                                          |
| `--batch-size`              | 16      | Lower if you hit OOM on GPU/CPU memory                          |
| `--lr`                      | 1e-4    | AdamW learning rate                                             |
| `--freeze-backbone-epochs`  | 2       | Train only the head first, then unfreeze the backbone           |
| `--num-workers`             | 4       | DataLoader workers; set to 0 if you hit multiprocessing issues  |

The script handles the dataset's class imbalance (train/ is roughly 3:1
PNEUMONIA:NORMAL) with a weighted random sampler, so the model isn't just
learning to predict the majority class.

## Output

- `training_output/resnet50_se_best.pt` — best checkpoint by validation F1
- `training_output/resnet50_se_last.pt` — final epoch's checkpoint
- `training_output/training_log.csv` — per-epoch loss/accuracy/precision/recall/F1

At the end, the script reloads the best checkpoint and reports test-set
metrics with a confusion matrix.

## Using the trained checkpoint in the app

```bash
cp training_output/resnet50_se_best.pt ../model-weights/resnet50_se_best.pt
docker compose restart backend
```

The backend will load it automatically and `is_demo_mode` will switch to
`false` in both the API and the UI banner.
