"""
FastAPI backend for the pneumonia detection demo.

Endpoints:
  GET  /api/health        — service + model status
  GET  /api/labels        — the 14 ChestX-ray8 finding labels
  POST /api/predict       — run inference on an uploaded chest X-ray
  POST /api/gradcam       — run inference + return a Grad-CAM overlay (base64 PNG)

This service implements ONE base model from the dissertation's multi-model
ensemble (ResNet50 + SE blocks, Section 3.5). See app/model.py for details
on demo-mode behaviour when no trained checkpoint is present.
"""

from __future__ import annotations

import base64
import logging
import time

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.gradcam import GradCAM, overlay_heatmap_png
from app.model import LABELS, PNEUMONIA_INDEX, build_model
from app.preprocessing import preprocess_image, preprocessed_preview_png

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("pneumonia_app.main")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}

app = FastAPI(
    title="Pneumonia Detection Demo API",
    description=(
        "Demo inference service implementing the ResNet50+SE base model "
        "described in Section 3.5 of the dissertation 'Multi-Model Deep "
        "Learning System for Pneumonia Detection in Chest X-rays' "
        "(Mautsa, H240798C)."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model loaded once at startup ─────────────────────────────────────────────
MODEL, IS_DEMO_MODE = build_model(DEVICE)
GRADCAM_TARGET_LAYER = MODEL.backbone.layer4[-1]


class Finding(BaseModel):
    label: str
    probability: float


class PredictResponse(BaseModel):
    findings: list[Finding]
    pneumonia_probability: float
    is_demo_mode: bool
    inference_ms: float
    device: str


class GradCamResponse(BaseModel):
    findings: list[Finding]
    pneumonia_probability: float
    is_demo_mode: bool
    heatmap_png_base64: str
    preview_png_base64: str
    inference_ms: float
    device: str


def _validate_upload(file: UploadFile, data: bytes) -> None:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Upload a PNG or JPEG image.",
        )
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large. Maximum size is 15 MB.")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": DEVICE,
        "is_demo_mode": IS_DEMO_MODE,
        "model": "ResNet50 + SE blocks (Section 3.5, Mautsa H240798C)",
    }


@app.get("/api/labels")
def labels() -> dict:
    return {"labels": LABELS, "pneumonia_index": PNEUMONIA_INDEX}


@app.post("/api/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)) -> PredictResponse:
    data = await file.read()
    _validate_upload(file, data)

    try:
        tensor = preprocess_image(data)
    except Exception as exc:  # noqa: BLE001
        log.exception("Preprocessing failed")
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc

    batch = tensor.unsqueeze(0).to(DEVICE)

    start = time.perf_counter()
    with torch.no_grad():
        probs = MODEL(batch).squeeze(0).cpu().numpy()
    elapsed_ms = (time.perf_counter() - start) * 1000

    findings = [
        Finding(label=lbl, probability=float(p))
        for lbl, p in sorted(zip(LABELS, probs), key=lambda x: x[1], reverse=True)
    ]

    return PredictResponse(
        findings=findings,
        pneumonia_probability=float(probs[PNEUMONIA_INDEX]),
        is_demo_mode=IS_DEMO_MODE,
        inference_ms=round(elapsed_ms, 2),
        device=DEVICE,
    )


@app.post("/api/gradcam", response_model=GradCamResponse)
async def gradcam(file: UploadFile = File(...)) -> GradCamResponse:
    data = await file.read()
    _validate_upload(file, data)

    try:
        tensor = preprocess_image(data)
        preview_png = preprocessed_preview_png(data)
    except Exception as exc:  # noqa: BLE001
        log.exception("Preprocessing failed")
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc

    batch = tensor.unsqueeze(0).to(DEVICE)
    batch.requires_grad_(False)

    cam_engine = GradCAM(MODEL, GRADCAM_TARGET_LAYER)
    start = time.perf_counter()
    try:
        # Single forward+backward pass — GradCAM.generate() runs the forward
        # pass internally and returns the probs alongside the CAM so we
        # don't run the model twice.
        with torch.enable_grad():
            batch_grad = batch.clone().requires_grad_(True)
            cam, probs_tensor = cam_engine.generate(
                batch_grad, class_idx=PNEUMONIA_INDEX, out_size=224
            )
            probs = probs_tensor.detach().squeeze(0).cpu().numpy()
    finally:
        cam_engine.remove_hooks()
    elapsed_ms = (time.perf_counter() - start) * 1000

    preview_arr = cv2.cvtColor(
        cv2.imdecode(np.frombuffer(preview_png, np.uint8), cv2.IMREAD_GRAYSCALE),
        cv2.COLOR_GRAY2RGB,
    )
    heatmap_png = overlay_heatmap_png(preview_arr, cam)

    findings = [
        Finding(label=lbl, probability=float(p))
        for lbl, p in sorted(zip(LABELS, probs), key=lambda x: x[1], reverse=True)
    ]

    return GradCamResponse(
        findings=findings,
        pneumonia_probability=float(probs[PNEUMONIA_INDEX]),
        is_demo_mode=IS_DEMO_MODE,
        heatmap_png_base64=base64.b64encode(heatmap_png).decode("ascii"),
        preview_png_base64=base64.b64encode(preview_png).decode("ascii"),
        inference_ms=round(elapsed_ms, 2),
        device=DEVICE,
    )
