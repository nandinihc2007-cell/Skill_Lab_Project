import io
import json
import math
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.attribute_map import CUISINES, FLAVOURS
from src.model import FoodAttributeClassifier

ROOT_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT_DIR / "static"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
CONFIG_PATH = ROOT_DIR / "config.yaml"
DB_PATH = ROOT_DIR / "predictions.db"

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_BYTES = 10 * 1024 * 1024

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL: FoodAttributeClassifier | None = None
EVAL_TRANSFORM: transforms.Compose | None = None
CHECKPOINT_WARNING: str | None = None


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id TEXT NOT NULL UNIQUE,
                image_name TEXT NOT NULL,
                status TEXT NOT NULL,
                detected_attributes TEXT NOT NULL,
                top_score REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_prediction(record: dict[str, Any]) -> dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, image_name, status, detected_attributes, top_score, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record["prediction_id"],
                record["image_name"],
                record["status"],
                record["detected_attributes"],
                record["top_score"],
                record["timestamp"],
            ),
        )
        conn.commit()
        record["id"] = cur.lastrowid
    return record


def list_predictions(status: str = "all", q: str = "") -> list[dict[str, Any]]:
    sql = (
        "SELECT id, prediction_id, image_name, status, detected_attributes, top_score, timestamp "
        "FROM predictions WHERE 1=1"
    )
    params: list[Any] = []
    if status in {"food", "rejected"}:
        sql += " AND status = ?"
        params.append(status)
    if q.strip():
        like = f"%{q.strip().lower()}%"
        sql += " AND (LOWER(prediction_id) LIKE ? OR LOWER(image_name) LIKE ? OR LOWER(detected_attributes) LIKE ?)"
        params.extend([like, like, like])
    sql += " ORDER BY timestamp DESC, id DESC"

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {"data": {"image_size": 224}, "model": {"pretrained": False, "multi_scale": {"enabled": True}}}
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def try_load_model() -> None:
    global MODEL, EVAL_TRANSFORM, CHECKPOINT_WARNING
    cfg = load_config()
    cfg.setdefault("model", {})["pretrained"] = False
    image_size = int(cfg.get("data", {}).get("image_size", 224))
    EVAL_TRANSFORM = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    ckpt_path = CHECKPOINTS_DIR / "multiscale_best.pt"
    if not ckpt_path.exists():
        MODEL = None
        CHECKPOINT_WARNING = "checkpoints/multiscale_best.pt not found"
        return

    model = FoodAttributeClassifier(cfg).to(DEVICE)
    state = torch.load(ckpt_path, map_location=DEVICE)
    if isinstance(state, dict):
        state_dict = state.get("model_state_dict") or state.get("state_dict") or state
    else:
        state_dict = state
    try:
        model.load_state_dict(state_dict, strict=False)
        CHECKPOINT_WARNING = None
    except RuntimeError as exc:
        MODEL = None
        CHECKPOINT_WARNING = f"Checkpoint shape mismatch: {exc}"
        return

    model.eval()
    MODEL = model

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    try_load_model()
    yield


app = FastAPI(title="Food Attribute Classification Server", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "device": str(DEVICE),
        "checkpoint_loaded": MODEL is not None,
        "warning": CHECKPOINT_WARNING,
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, filename in (("baseline", "baseline_metrics.json"), ("multiscale", "multiscale_metrics.json")):
        path = CHECKPOINTS_DIR / filename
        if path.exists():
            payload[key] = json.loads(path.read_text(encoding="utf-8"))
    return payload


@app.get("/history")
def history(status: str = Query(default="all"), q: str = Query(default="")) -> dict[str, Any]:
    records = list_predictions(status=status, q=q)
    return {"records": records, "count": len(records)}

def _calibrate_probs(logits: torch.Tensor, temperature: float = 1.5) -> list[float]:
    scaled = logits / max(temperature, 1e-3)
    return torch.softmax(scaled, dim=-1).detach().cpu().tolist()


def _low_confidence_safeguard(
    c_probs: list[float],
    f_probs: list[float],
    c_labels: list[str],
    min_top_cuisine: float = 0.55,
    min_margin: float = 0.15,
    max_entropy: float = 0.80,
) -> tuple[bool, str]:
    if not c_probs or not f_probs:
        return False, "Low Confidence / Unrecognized Dish: missing model outputs."

    ranked = sorted(zip(c_labels, c_probs), key=lambda x: x[1], reverse=True)
    top_label, top_prob = ranked[0]
    second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
    margin = top_prob - second_prob

    entropy = -sum(p * math.log(max(p, 1e-12)) for p in c_probs) / math.log(max(len(c_probs), 2))
    top_flavour = max(f_probs)

    if top_label.lower() == "other" and top_prob < 0.70:
        return False, "Non-food or unrecognized dish."
    if top_prob < min_top_cuisine and top_flavour < 0.60:
        return False, "Low Confidence / Unrecognized Dish: weak cuisine and flavour scores."
    if margin < min_margin and top_prob < 0.70:
        return False, "Low Confidence / Unrecognized Dish: ambiguous cuisine probabilities."
    if entropy > max_entropy:
        return False, "Low Confidence / Unrecognized Dish: high prediction entropy."
    return True, "ok"


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(default=0.3),
) -> dict[str, Any]:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported image type. Use JPEG, PNG, or WebP.")

    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds 10 MB limit.")

    try:
        with Image.open(io.BytesIO(raw)) as img_check:
            img_check.verify()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    if MODEL is None or EVAL_TRANSFORM is None:
        raise HTTPException(
            status_code=503,
            detail=CHECKPOINT_WARNING or "Model checkpoint is not loaded.",
        )

    tensor = EVAL_TRANSFORM(image).unsqueeze(0).to(DEVICE)
    temp_c = float(getattr(MODEL, "cuisine_temp", 1.5))
    temp_f = float(getattr(MODEL, "flavour_temp", 1.5))

    with torch.inference_mode():
        c_logits, f_logits = MODEL(tensor)
        c_probs = _calibrate_probs(c_logits.squeeze(0), temperature=temp_c)
        f_probs = _calibrate_probs(f_logits.squeeze(0), temperature=temp_f)

    is_food, gate_reason = _low_confidence_safeguard(c_probs, f_probs, CUISINES)

    cuisine_scores = [
        {"label": name, "score": round(prob * 100, 1), "detected": is_food and prob >= threshold}
        for name, prob in zip(CUISINES, c_probs)
    ]
    flavour_scores = [
        {"label": name, "score": round(prob * 100, 1), "detected": is_food and prob >= threshold}
        for name, prob in zip(FLAVOURS, f_probs)
    ]

    detected = [x["label"] for x in cuisine_scores if x["detected"]] + [
        x["label"] for x in flavour_scores if x["detected"]
    ]
    if is_food and not detected:
        top_cuisine = max(cuisine_scores, key=lambda x: x["score"])["label"]
        top_flavour = max(flavour_scores, key=lambda x: x["score"])["label"]
        detected = [top_cuisine, top_flavour]

    record = insert_prediction(
        {
            "prediction_id": f"PR-{uuid.uuid4().hex[:8].upper()}",
            "image_name": file.filename or "uploaded-image.jpg",
            "status": "food" if is_food else "rejected",
            "detected_attributes": ", ".join(detected) if is_food else "Low Confidence / Unrecognized Dish",
            "top_score": round(max(c_probs + f_probs) * 100.0, 1),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )
    return {
        "record": record,
        "cuisine": cuisine_scores,
        "flavour": flavour_scores,
        "is_food": is_food,
        "gate_reason": gate_reason,
    }

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")