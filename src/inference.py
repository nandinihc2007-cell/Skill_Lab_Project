from contextlib import asynccontextmanager
from functools import lru_cache
from io import BytesIO
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
import torch.nn as nn
import torchvision.transforms as T
import yaml

# Configuration defaults (can later be overridden via config.yaml)
MAX_FILE_BYTES: int = 10 * 1024 * 1024  # 10 MB limit -> 413 if exceeded
ALLOWED_IMAGE_TYPES: Dict[str, str] = {
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/png": "PNG",
}

DEFAULT_DISHES: List[str] = [
    "apple_pie",
    "baklava",
    "beef_carpaccio",
    "biryani",
    "burger",
    "caesar_salad",
    "cheesecake",
    "chicken_curry",
    "chocolate_cake",
    "ramen",
]
DEFAULT_CUISINES: List[str] = [
    "American",
    "Indian",
    "Italian",
    "Japanese",
    "Mediterranean",
    "Mexican",
    "Middle Eastern",
    "Other",
]
DEFAULT_FLAVOURS: List[str] = [
    "Sweet",
    "Savory",
    "Spicy",
    "Sour",
    "Umami",
]


@lru_cache(maxsize=1)
def get_device() -> torch.device:
    """Cache and return the active torch device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def get_transform() -> T.Compose:
    """Cache standard image preprocessing transform."""
    return T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

@lru_cache(maxsize=1)
def get_label_maps() -> Dict[str, List[str]]:
    """
    Load taxonomy labels from src/attribute_map.py if available,
    otherwise fall back to placeholder lists.
    """
    try:
        from src import attribute_map  # type: ignore

        dishes = getattr(attribute_map, "DISH_LABELS", DEFAULT_DISHES)
        cuisines = getattr(
            attribute_map,
            "CUISINES",
            getattr(attribute_map, "CUISINE_LABELS", DEFAULT_CUISINES),
        )
        flavours = getattr(
            attribute_map,
            "FLAVOURS",
            getattr(attribute_map, "FLAVOUR_LABELS", DEFAULT_FLAVOURS),
        )
        return {
            "dishes": list(dishes),
            "cuisines": list(cuisines),
            "flavours": list(flavours),
        }
    except Exception:
        return {
            "dishes": DEFAULT_DISHES,
            "cuisines": DEFAULT_CUISINES,
            "flavours": DEFAULT_FLAVOURS,
        }


class _FallbackClassifier(nn.Module):
    """Lightweight placeholder model so /health and /predict work before model.py is ready."""

    def __init__(self, num_dishes: int, num_cuisines: int, num_flavours: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        in_features = 3
        self.dish_head = nn.Linear(in_features, num_dishes)
        self.cuisine_head = nn.Linear(in_features, num_cuisines)
        self.flavour_head = nn.Linear(in_features, num_flavours)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled = self.flatten(self.pool(x))
        return {
            "dish": self.dish_head(pooled),
            "cuisine": self.cuisine_head(pooled),
            "flavour": self.flavour_head(pooled),
        }


def _load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load project configuration from config.yaml if present."""
    path = Path(config_path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


@lru_cache(maxsize=1)
def load_model_cached() -> Tuple[nn.Module, str]:
    """
    Cache and load the model once. Uses src.model if Member 2's class is ready,
    otherwise uses the lightweight fallback classifier.
    """
    device = get_device()
    labels = get_label_maps()

    try:
        from src import model as model_mod  # type: ignore

        if hasattr(model_mod, "FoodAttributeClassifier"):
            config = _load_config("config.yaml")
            model = model_mod.FoodAttributeClassifier(config)
            ckpt_path = os.getenv("MODEL_CHECKPOINT", "")
            if ckpt_path and os.path.exists(ckpt_path):
                state = torch.load(ckpt_path, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    model.load_state_dict(state["model_state_dict"], strict=False)
                elif isinstance(state, dict):
                    model.load_state_dict(state, strict=False)
            model.to(device).eval()
            return model, "FoodAttributeClassifier"
    except Exception:
        pass

    fallback = _FallbackClassifier(
        num_dishes=len(labels["dishes"]),
        num_cuisines=len(labels["cuisines"]),
        num_flavours=len(labels["flavours"]),
    ).to(device).eval()
    return fallback, "FallbackClassifier"


def _warmup_model(model: nn.Module) -> None:
    """Run a single dummy forward pass on startup so first inference is fast."""
    device = get_device()
    dummy = torch.zeros((1, 3, 224, 224), device=device, dtype=torch.float32)
    with torch.inference_mode():
        _ = model(dummy)


def _validate_and_decode_image(raw_bytes: bytes, content_type: str | None) -> Image.Image:
    """
    Perform byte-level size, format/MIME, and decode checks:
    - 413: file larger than MAX_FILE_BYTES
    - 415: unsupported format/MIME type
    - 400: empty or corrupted image bytes
    """
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(raw_bytes) > MAX_FILE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File size ({len(raw_bytes)} bytes) exceeds maximum allowed ({MAX_FILE_BYTES} bytes).",
        )

    try:
        img = Image.open(BytesIO(raw_bytes))
        img.verify()
        img = Image.open(BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    detected_fmt = (img.format or "").upper()
    allowed_formats = set(ALLOWED_IMAGE_TYPES.values())

    if content_type and content_type.lower() not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{content_type}'. Allowed: JPEG, PNG.",
        )

    if detected_fmt not in allowed_formats:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image format '{detected_fmt or 'unknown'}'. Allowed: JPEG, PNG.",
        )

    return ImageOps.exif_transpose(img).convert("RGB")


def _format_top_predictions(logits: torch.Tensor, names: List[str], top_k: int = 3) -> List[Dict[str, Any]]:
    probs = torch.softmax(logits.squeeze(0), dim=-1)
    k = min(top_k, probs.shape[-1])
    values, indices = torch.topk(probs, k=k)
    return [
        {
            "label": names[idx.item()] if idx.item() < len(names) else f"class_{idx.item()}",
            "confidence": round(float(val.item()), 4),
        }
        for val, idx in zip(values, indices)
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    model, model_name = load_model_cached()
    _warmup_model(model)
    app.state.model_loaded = True
    app.state.model_name = model_name
    yield
    app.state.model_loaded = False


app = FastAPI(
    title="Food-101 Multi-Task Attribute Inference API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "service": "Food-101 Inference API",
        "status": "running",
        "endpoints": ["/", "/health", "/predict"],
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": bool(getattr(app.state, "model_loaded", False)),
        "model_type": getattr(app.state, "model_name", "unknown"),
        "device": str(get_device()),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    raw_bytes = await file.read()
    image = _validate_and_decode_image(raw_bytes, file.content_type)

    tensor = get_transform()(image).unsqueeze(0).to(get_device())
    model, model_name = load_model_cached()
    labels = get_label_maps()

    with torch.inference_mode():
        outputs = model(tensor)

    dish_logits: torch.Tensor | None
    if isinstance(outputs, dict):
        dish_logits = outputs.get("dish")
        cuisine_logits = outputs.get("cuisine")
        flavour_logits = outputs.get("flavour")
    elif isinstance(outputs, (tuple, list)) and len(outputs) == 2:
        dish_logits = None
        cuisine_logits, flavour_logits = outputs
    elif isinstance(outputs, (tuple, list)) and len(outputs) >= 3:
        dish_logits, cuisine_logits, flavour_logits = outputs[0], outputs[1], outputs[2]
    else:
        dish_logits = outputs
        cuisine_logits = torch.zeros((1, len(labels["cuisines"])), device=tensor.device)
        flavour_logits = torch.zeros((1, len(labels["flavours"])), device=tensor.device)

    result = {
        "filename": file.filename,
        "model_type": model_name,
        "top_dish": (
            _format_top_predictions(dish_logits, labels["dishes"], top_k=3)
            if dish_logits is not None
            else []
        ),
        "top_cuisines": _format_top_predictions(cuisine_logits, labels["cuisines"], top_k=2),
        "top_flavours": _format_top_predictions(flavour_logits, labels["flavours"], top_k=2),
    }
    return JSONResponse(status_code=200, content=result)