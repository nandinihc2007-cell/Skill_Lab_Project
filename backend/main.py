from contextlib import asynccontextmanager
from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path
from typing import Any, Dict, List
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
import torchvision.transforms as T
import yaml

from backend.db import fetch_history, init_db, save_prediction
from src.attribute_map import CUISINES, FLAVOURS
from src.model import FoodAttributeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
CONFIG_PATH = BASE_DIR / "config.yaml"

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRANSFORM = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

_model: FoodAttributeClassifier | None = None
_model_loaded: bool = False


def load_config() -> Dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_model() -> FoodAttributeClassifier:
    global _model, _model_loaded
    if _model is None:
        config = load_config()
        model = FoodAttributeClassifier(config)

        ckpt_env = os.getenv("MODEL_CHECKPOINT", "")
        candidates = [
            Path(ckpt_env) if ckpt_env else None,
            BASE_DIR / "checkpoints" / "multiscale_best.pt",
            BASE_DIR / "checkpoints" / "baseline_best.pt",
        ]
        for ckpt in candidates:
            if ckpt and ckpt.exists():
                state = torch.load(ckpt, map_location=DEVICE)
                if isinstance(state, dict) and "model_state_dict" in state:
                    model.load_state_dict(state["model_state_dict"], strict=False)
                elif isinstance(state, dict):
                    model.load_state_dict(state, strict=False)
                print(f"Loaded checkpoint: {ckpt}")
                break
        else:
            print("Warning: No .pt checkpoint found in checkpoints/. Running with current weights.")

        model.to(DEVICE).eval()
        _model = model
        _model_loaded = True
    return _model


def decode_image(raw_bytes: bytes, content_type: str | None) -> Image.Image:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")
    if content_type and content_type.lower() not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only JPG, PNG, and WebP images are allowed.")
    try:
        img = Image.open(BytesIO(raw_bytes))
        img.verify()
        img = Image.open(BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc
    return ImageOps.exif_transpose(img).convert("RGB")


def format_scores(logits: torch.Tensor, names: List[str], top_k: int = 3) -> List[Dict[str, Any]]:
    probs = torch.softmax(logits.squeeze(0), dim=-1)
    k = min(top_k, probs.shape[-1])
    values, indices = torch.topk(probs, k=k)
    return [
        {
            "label": names[int(idx.item())],
            "score": round(float(val.item()) * 100.0, 1),
        }
        for val, idx in zip(values, indices)
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    get_model()
    yield


app = FastAPI(title="Food Attribute Classifier API", lifespan=lifespan)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_home():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": _model_loaded,
        "device": str(DEVICE),
    }


@app.get("/history")
def history() -> Dict[str, Any]:
    return {"records": fetch_history()}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
) -> JSONResponse:
    raw_bytes = await file.read()
    image = decode_image(raw_bytes, file.content_type)
    tensor = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    model = get_model()
    with torch.inference_mode():
        cuisine_logits, flavour_logits = model(tensor)

    top_cuisine = format_scores(cuisine_logits, CUISINES, top_k=3)
    top_flavour = format_scores(flavour_logits, FLAVOURS, top_k=3)

    thresh_pct = threshold * 100.0
    detected = [
        f"{item['label']} ({item['score']}%)"
        for item in (top_cuisine[:1] + top_flavour[:2])
        if item["score"] >= thresh_pct
    ]
    all_top_scores = [x["score"] for x in (top_cuisine + top_flavour)]
    best_score = max(all_top_scores) if all_top_scores else 0.0

    pred_id = f"PR-{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.now(timezone.utc).isoformat()
    record = save_prediction(
        prediction_id=pred_id,
        image_name=file.filename or "upload.jpg",
        status="food",
        detected_attributes=", ".join(detected) if detected else "None above threshold",
        top_score=best_score,
        timestamp=timestamp,
    )

    return JSONResponse(
        status_code=200,
        content={
            "cuisine": top_cuisine,
            "flavour": top_flavour,
            "record": record,
        },
    )