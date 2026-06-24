# Pneumonia Detection Demo — Containerised Web App

A containerised demo of the deep-learning pneumonia detection system
described in **Mautsa (H240798C), Chapter 3 — "Multi-Model Deep Learning
System for Pneumonia Detection in Chest X-rays"**.

## Scope

The dissertation's full system is a four-model ensemble (ResNet50,
DenseNet121, EfficientNetB4, ViT-B/16) with SE-block/self-attention
variants, U-Net + Mask2Former segmentation, PyRadiomics feature fusion,
and Bayesian-optimised ensembling (`section38_experiments.py`).

This app implements **one base model end-to-end as a runnable system**:

- **ResNet50 + Squeeze-and-Excitation blocks** (Section 3.5.1 / 3.5.3),
  with the exact preprocessing pipeline (Section 3.4: Gaussian denoise →
  CLAHE → morphological opening) and classification head (Section 3.5.2:
  Dropout 0.4 → Linear → Sigmoid) from the dissertation.
- **Grad-CAM** localisation overlay (Section 3.7).

The backbone uses genuine ImageNet weights. **No trained checkpoint for
the pneumonia classification head exists yet** — training requires the
ChestX-ray8 dataset and GPU time that are outside the scope of this app.
The backend therefore runs in **demo mode** by default: outputs are
mathematically valid but not clinically meaningful (the head is randomly
initialised). This is clearly flagged in both the API (`is_demo_mode`)
and the UI. See "Using a trained checkpoint" below to plug in real
weights once you've trained the model with `section38_experiments.py`.

## Architecture

```
┌─────────────────┐      HTTP/JSON       ┌──────────────────────┐
│  React frontend  │ ───────────────────▶│   FastAPI backend     │
│  (nginx, :5173)  │ ◀─────────────────── │   (PyTorch, :8000)    │
└─────────────────┘     predictions /     └──────────────────────┘
                          Grad-CAM PNG              │
                                                     ▼
                                          ResNet50 + SE blocks
                                          (Section 3.5, dissertation)
```

- `backend/` — FastAPI service. `app/model.py` (architecture),
  `app/preprocessing.py` (Section 3.4 pipeline), `app/gradcam.py`
  (Section 3.7), `app/main.py` (API).
- `frontend/` — React + Vite single-page app, built and served via nginx.
- `docker-compose.yml` — runs both services together.
- `model-weights/` — mount point for an optional trained checkpoint.

## Training data and scope note

The dissertation's methodology chapter specifies ChestX-ray8 (14-label,
multi-label). The training data actually being used for this
implementation is the **Kaggle "Chest X-Ray Images (Pneumonia)" dataset**
(binary: NORMAL / PNEUMONIA) — a deliberate scope decision, not an
oversight. The model architecture is left unchanged (still the
dissertation's 14-class head); see `backend/training/README.md` and
`backend/training/dataset.py` for exactly how binary labels map into that
14-class space, and the resulting limitation that only the Pneumonia
output channel ends up trained on real signal.

If the dissertation text still describes ChestX-ray8/14-label as the
methodology, this divergence between what's written and what's
implemented should be reconciled in the dissertation itself — either by
documenting the binary Kaggle approach as the actual implementation, or
by framing this app as a scoped-down demonstrator while the full
multi-label design remains the dissertation's intended approach.

## Training the model

You can use the provided setup script to automatically train the model if weights are missing:

```bash
chmod +x run_setup.sh
./run_setup.sh
```

Alternatively, to run training manually:

```bash
cd backend
pip install -r requirements.txt
python -m training.train --data-root /path/to/chest_xray --epochs 10
```

See `backend/training/README.md` for full details, expected dataset
layout, and flags. The resulting checkpoint drops straight into
`model-weights/resnet50_se_best.pt` for the backend to pick up.

## Running it

```bash
docker compose up --build
```

- Frontend: http://localhost:5173
- Backend API: http://localhost:8000 (docs at `/docs`)

First boot downloads ImageNet ResNet50 weights (~100 MB) inside the
backend container — this requires outbound internet access from the
Docker host.

## API

| Endpoint          | Method | Description                                            |
|--------------------|--------|----------------------------------------------------------|
| `/api/health`      | GET    | Service + demo-mode status                              |
| `/api/labels`      | GET    | The 14 ChestX-ray8 finding labels                        |
| `/api/predict`     | POST   | Upload a chest X-ray (`file` field), get probabilities   |
| `/api/gradcam`     | POST   | Same, plus a base64 PNG Grad-CAM overlay for "Pneumonia" |

## Using a trained checkpoint

Train with `backend/training/train.py` against this Kaggle binary
dataset (see "Training the model" above and `backend/training/README.md`
for the labelling caveat), then place the resulting checkpoint at:

```
model-weights/resnet50_se_best.pt
```

Restart the backend (`docker compose restart backend`). It will load the
checkpoint automatically and `is_demo_mode` will switch to `false`.

## Notes

- This is a research/educational demo, not a medical device. It must not
  be used for actual clinical diagnosis.
- GPU acceleration: if an NVIDIA GPU + nvidia-container-toolkit are
  available on the host, add a `deploy.resources.reservations.devices`
  GPU block to the `backend` service in `docker-compose.yml`; the code
  already auto-detects CUDA via `torch.cuda.is_available()`.
