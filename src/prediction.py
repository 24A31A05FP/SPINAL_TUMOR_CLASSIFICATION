"""Reusable model loading and tumor classification prediction functions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
from PIL import Image
import tensorflow as tf

from src.preprocessing import (
    CLASS_NAMES,
    IMAGE_SIZE,
    load_and_resize_image,
    preprocess_for_model,
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

MODEL_FILE_MAP: Dict[str, Path] = {
    "CNN": MODELS_DIR / "cnn_model.keras",
    "MobileNetV2": MODELS_DIR / "mobilenet_model.keras",
    "ResNet50": MODELS_DIR / "resnet50_model.keras",
}


def get_available_models() -> Dict[str, bool]:
    """Return availability status of each trained Keras model file."""
    return {name: path.is_file() for name, path in MODEL_FILE_MAP.items()}


def load_trained_model(model_name: str) -> tf.keras.Model:
    """Load a trained Keras model from models/ with clear error handling."""
    if model_name not in MODEL_FILE_MAP:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {list(MODEL_FILE_MAP.keys())}"
        )

    model_path = MODEL_FILE_MAP[model_name]
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model weights not found at '{model_path}'. "
            "Run 'python train.py' to train and save the models first."
        )

    try:
        return tf.keras.models.load_model(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load {model_name} from '{model_path}': {exc}") from exc


def predict_tumor(
    image_source: Union[Path, str, bytes, Image.Image],
    model_name: str,
    model: tf.keras.Model | None = None,
) -> Dict[str, Any]:
    """Preprocess an MRI image and predict tumor class & class-wise probabilities."""
    loaded_model = model if model is not None else load_trained_model(model_name)

    # Exact same resize + model-specific preprocessing used during training
    img_arr = load_and_resize_image(image_source, target_size=IMAGE_SIZE)
    proc_arr = preprocess_for_model(img_arr, model_name=model_name)
    batch = np.expand_dims(proc_arr, axis=0)

    preds = loaded_model.predict(batch, verbose=0)
    probs = np.asarray(preds[0], dtype=np.float64)

    if probs.shape != (len(CLASS_NAMES),):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} class probabilities from {model_name}, got shape {probs.shape}."
        )

    # Normalize defensively in case of floating-point drift
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    class_probs = {cls_name: round(float(probs[i]), 6) for i, cls_name in enumerate(CLASS_NAMES)}

    return {
        "model_name": model_name,
        "predicted_index": pred_idx,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": class_probs,
    }
