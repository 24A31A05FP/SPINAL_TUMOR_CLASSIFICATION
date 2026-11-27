"""Unit tests for image validation, preprocessing, stratified splitting, and prediction."""

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.preprocessing import (
    CLASS_NAMES,
    IMAGE_SIZE,
    generate_synthetic_dataset,
    load_and_resize_image,
    load_dataset_paths,
    preprocess_for_model,
    split_dataset_stratified,
    validate_image_file,
)


def test_validate_image_file_accepts_valid_png(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(img_path)
    ok, msg = validate_image_file("sample.png", img_path.read_bytes())
    assert ok is True
    assert "Valid" in msg


def test_validate_image_file_rejects_invalid_extension():
    ok, msg = validate_image_file("scan.txt", b"not an image at all")
    assert ok is False
    assert "Unsupported" in msg


def test_load_and_resize_image_shape():
    img = Image.new("L", (200, 150), color=128)
    arr = load_and_resize_image(img, target_size=IMAGE_SIZE)
    assert arr.shape == (128, 128, 3)
    assert arr.dtype == np.float32


def test_preprocess_for_model_consistency():
    arr = np.full((128, 128, 3), 255.0, dtype=np.float32)
    cnn_out = preprocess_for_model(arr, "CNN")
    mob_out = preprocess_for_model(arr, "MobileNetV2")
    res_out = preprocess_for_model(arr, "ResNet50")

    assert np.allclose(cnn_out, 1.0)
    assert np.allclose(mob_out, 1.0)
    assert res_out.shape == (128, 128, 3)


def test_synthetic_dataset_and_stratified_split(tmp_path: Path):
    ds_dir = generate_synthetic_dataset(output_dir=tmp_path, samples_per_class=20, seed=7)
    paths, labels, counts = load_dataset_paths(ds_dir)
    assert sum(counts.values()) == 60
    assert len(CLASS_NAMES) == 3

    splits = split_dataset_stratified(paths, labels, val_ratio=0.15, test_ratio=0.15, random_state=42)
    train_p, train_y = splits["train"]
    val_p, val_y = splits["val"]
    test_p, test_y = splits["test"]

    assert len(set(train_p) & set(val_p)) == 0
    assert len(set(train_p) & set(test_p)) == 0
    assert len(set(val_p) & set(test_p)) == 0
    assert len(train_y) + len(val_y) + len(test_y) == 60
