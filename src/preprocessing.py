"""Image loading, validation, model-specific preprocessing, and dataset splitting."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
import tensorflow as tf

CLASS_NAMES: List[str] = ["Astrocytoma", "Ependymoma", "Hemangioblastoma"]
IMAGE_SIZE: Tuple[int, int] = (128, 128)
ALLOWED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SYNTHETIC_DEMO_DIR = DATA_DIR / "synthetic_demo"


def validate_image_file(file_name: str, file_bytes: bytes) -> Tuple[bool, str]:
    """Validate uploaded image extension and verify it can be decoded by Pillow."""
    if not file_name:
        return False, "File name is missing."

    ext = Path(file_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return (
            False,
            f"Unsupported image format '{ext}'. Please upload a JPG, JPEG, or PNG image.",
        )

    if not file_bytes or len(file_bytes) < 16:
        return False, "Uploaded file is empty or corrupted."

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
    except Exception as exc:
        return False, f"Invalid or corrupted image file: {exc}"

    return True, "Valid image file."


def load_and_resize_image(
    source: Union[Path, str, bytes, Image.Image],
    target_size: Tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Load an image, convert to RGB, resize to 128x128, and return float32 array in [0, 255]."""
    if isinstance(source, Image.Image):
        rgb = source.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)

    if isinstance(source, (str, Path)):
        image_input: Union[Path, str, io.BytesIO] = source
    elif isinstance(source, bytes):
        image_input = io.BytesIO(source)
    else:
        raise TypeError(f"Unsupported image source type: {type(source)}")

    with Image.open(image_input) as img:
        rgb = img.convert("RGB").resize(target_size, Image.Resampling.BILINEAR)
        return np.asarray(rgb, dtype=np.float32)


def preprocess_for_model(img_array: np.ndarray, model_name: str) -> np.ndarray:
    """Apply exact model-specific preprocessing shared by training and inference.

    Args:
        img_array: Float32 array in [0, 255] with shape (H, W, 3) or (N, H, W, 3).
        model_name: One of 'CNN', 'MobileNetV2', or 'ResNet50'.
    """
    arr = img_array.astype(np.float32, copy=True)
    key = model_name.strip().lower()

    if key in ("cnn", "custom cnn"):
        return arr / 255.0
    if key == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    if key == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input(arr)

    raise ValueError(f"Unknown model_name '{model_name}'. Expected CNN, MobileNetV2, or ResNet50.")


def discover_dataset_dir(base_dir: Path = DATA_DIR) -> Tuple[Path, bool]:
    """Locate real class folders under data/, or fall back to data/synthetic_demo/."""
    real_exists = all((base_dir / cls_name).is_dir() for cls_name in CLASS_NAMES)
    if real_exists:
        return base_dir, False
    return base_dir / "synthetic_demo", True


def generate_synthetic_dataset(
    output_dir: Path = SYNTHETIC_DEMO_DIR,
    samples_per_class: int = 60,
    seed: int = 42,
) -> Path:
    """Create a clearly labelled synthetic 128x128 MRI-style demonstration dataset.

    These synthetic images are strictly for academic pipeline testing and
    never represent real patient MRI scans.
    """
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "SYNTHETIC_DATASET_NOTICE.txt").write_text(
        "SYNTHETIC DEMONSTRATION DATASET ONLY.\n"
        "Generated programmatically for testing classification & UI pipelines.\n"
        "These images are NOT real patient MRI scans.\n",
        encoding="utf-8",
    )

    for class_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = output_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)

        for i in range(samples_per_class):
            # Base dark MRI-like background with spinal column vertical band
            bg = rng.normal(loc=22, scale=6, size=(128, 128)).clip(0, 255).astype(np.uint8)
            img = Image.fromarray(bg, mode="L").convert("RGB")
            draw = ImageDraw.Draw(img)

            # Spinal canal silhouette
            cx = int(64 + rng.integers(-4, 5))
            draw.rectangle([cx - 14, 0, cx + 14, 128], fill=(55, 55, 60))
            draw.rectangle([cx - 6, 0, cx + 6, 128], fill=(85, 85, 92))

            # Distinct synthetic lesion patterns per tumor class
            cy = int(64 + rng.integers(-22, 23))
            if class_idx == 0:  # Astrocytoma: diffuse elongated oval lesion
                rx, ry = int(rng.integers(7, 11)), int(rng.integers(14, 21))
                draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(185, 185, 195))
            elif class_idx == 1:  # Ependymoma: bright central lesion with dark cystic core
                r = int(rng.integers(11, 16))
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(225, 225, 235))
                draw.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=(65, 65, 70))
            else:  # Hemangioblastoma: small compact high-intensity nodule + bright rim
                r = int(rng.integers(6, 10))
                ox = int(cx + rng.integers(-5, 6))
                draw.ellipse([ox - r, cy - r, ox + r, cy + r], fill=(248, 248, 255), outline=(210, 210, 220))

            # Subtle Gaussian noise
            arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 5.0, size=(128, 128, 3))
            arr = np.clip(arr, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(cls_dir / f"SYNTHETIC_{cls_name.lower()}_{i:03d}.png")

    return output_dir


def load_dataset_paths(dataset_dir: Path) -> Tuple[List[str], np.ndarray, Dict[str, int]]:
    """Scan class subfolders and return image paths, integer-encoded labels, and class counts."""
    image_paths: List[str] = []
    labels: List[int] = []
    class_counts: Dict[str, int] = {}

    for class_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = dataset_dir / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected class folder not found: {cls_dir}")

        files = sorted(
            [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS]
        )
        class_counts[cls_name] = len(files)
        for fpath in files:
            image_paths.append(str(fpath))
            labels.append(class_idx)

    if not image_paths:
        raise ValueError(f"No supported images found in {dataset_dir}.")

    return image_paths, np.asarray(labels, dtype=np.int32), class_counts


def split_dataset_stratified(
    image_paths: List[str],
    labels: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    """Split dataset into stratified train, validation, and test sets without data leakage."""
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1.0.")

    holdout_ratio = val_ratio + test_ratio
    train_paths, holdout_paths, train_y, holdout_y = train_test_split(
        image_paths,
        labels,
        test_size=holdout_ratio,
        stratify=labels,
        random_state=random_state,
    )

    rel_test_ratio = test_ratio / holdout_ratio
    val_paths, test_paths, val_y, test_y = train_test_split(
        holdout_paths,
        holdout_y,
        test_size=rel_test_ratio,
        stratify=holdout_y,
        random_state=random_state,
    )

    return {
        "train": (train_paths, train_y),
        "val": (val_paths, val_y),
        "test": (test_paths, test_y),
    }


def load_images_batch(image_paths: List[str], model_name: str) -> np.ndarray:
    """Load, resize (128x128), and preprocess a list of image paths for a specific model."""
    if not image_paths:
        raise ValueError("No image paths provided to load_images_batch.")
    imgs = [load_and_resize_image(p, target_size=IMAGE_SIZE) for p in image_paths]
    batch = np.stack(imgs, axis=0)
    return preprocess_for_model(batch, model_name=model_name)
