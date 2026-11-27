"""Training and evaluation pipeline for Custom CNN, MobileNetV2, and ResNet50."""

from __future__ import annotations

import argparse
import socket
from pathlib import Path
from typing import Any, Dict, List

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.evaluation import evaluate_model_on_test, save_all_evaluation_results, save_training_history_plot
from src.prediction import MODEL_FILE_MAP
from src.preprocessing import (
    CLASS_NAMES,
    IMAGE_SIZE,
    discover_dataset_dir,
    generate_synthetic_dataset,
    load_dataset_paths,
    load_images_batch,
    split_dataset_stratified,
)

INPUT_SHAPE = (*IMAGE_SIZE, 3)
NUM_CLASSES = len(CLASS_NAMES)


def build_custom_cnn() -> tf.keras.Model:
    """Build a lightweight, effective Custom CNN for 128x128x3 MRI classification."""
    model = models.Sequential(
        [
            layers.Input(shape=INPUT_SHAPE),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.25),
            layers.Dense(64, activation="relu"),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="Custom_CNN",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _build_transfer_model(backbone_name: str) -> tf.keras.Model:
    """Build MobileNetV2 or ResNet50 transfer learning model with graceful weight fallback."""
    if backbone_name == "MobileNetV2":
        backbone_cls = tf.keras.applications.MobileNetV2
    elif backbone_name == "ResNet50":
        backbone_cls = tf.keras.applications.ResNet50
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    # Use a short socket timeout so offline environments fall back quickly
    prev_timeout = socket.getdefaulttimeout()
    socket.setdefaulttimeout(10)
    try:
        base_model = backbone_cls(
            include_top=False,
            weights="imagenet",
            input_shape=INPUT_SHAPE,
        )
        base_model.trainable = False
    except Exception as exc:
        print(
            f"[WARN] Could not load ImageNet weights for {backbone_name} ({exc}). "
            "Falling back to random initialization (weights=None)."
        )
        base_model = backbone_cls(
            include_top=False,
            weights=None,
            input_shape=INPUT_SHAPE,
        )
        base_model.trainable = True
    finally:
        socket.setdefaulttimeout(prev_timeout)

    inputs = layers.Input(shape=INPUT_SHAPE)
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name=backbone_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate_all(epochs: int = 12, batch_size: int = 16, force_retrain: bool = False) -> None:
    """Prepare dataset, train missing models, and evaluate all three on the test split."""
    tf.keras.utils.set_random_seed(42)

    dataset_dir, is_synthetic = discover_dataset_dir()
    if is_synthetic and not all((dataset_dir / c).is_dir() for c in CLASS_NAMES):
        print("[INFO] No real dataset found under 'data/'. Generating synthetic demonstration dataset...")
        generate_synthetic_dataset(dataset_dir, samples_per_class=60, seed=42)

    paths, labels, class_counts = load_dataset_paths(dataset_dir)
    splits = split_dataset_stratified(paths, labels, val_ratio=0.15, test_ratio=0.15, random_state=42)
    train_paths, train_y = splits["train"]
    val_paths, val_y = splits["val"]
    test_paths, test_y = splits["test"]

    print(f"[INFO] Dataset: {dataset_dir} (synthetic={is_synthetic})")
    print(f"[INFO] Class counts: {class_counts}")
    print(f"[INFO] Split sizes -> Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")

    builders = {
        "CNN": build_custom_cnn,
        "MobileNetV2": lambda: _build_transfer_model("MobileNetV2"),
        "ResNet50": lambda: _build_transfer_model("ResNet50"),
    }

    all_results: List[Dict[str, Any]] = []

    for model_name, builder_fn in builders.items():
        model_path: Path = MODEL_FILE_MAP[model_name]
        model_path.parent.mkdir(parents=True, exist_ok=True)

        x_test = load_images_batch(test_paths, model_name=model_name)

        if model_path.is_file() and not force_retrain:
            print(f"[INFO] Reusing existing trained model: {model_path}")
            try:
                model = tf.keras.models.load_model(model_path)
            except Exception as exc:
                raise RuntimeError(f"Failed to load existing model '{model_path}': {exc}") from exc
        else:
            print(f"[INFO] Training {model_name}...")
            x_train = load_images_batch(train_paths, model_name=model_name)
            x_val = load_images_batch(val_paths, model_name=model_name)

            model = builder_fn()
            callbacks = [
                EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
                ModelCheckpoint(filepath=str(model_path), monitor="val_loss", save_best_only=True),
            ]
            history = model.fit(
                x_train,
                train_y,
                validation_data=(x_val, val_y),
                epochs=epochs,
                batch_size=batch_size,
                callbacks=callbacks,
                verbose=2,
            )
            save_training_history_plot(history.history, model_name)

            # Load best checkpoint saved by ModelCheckpoint
            if model_path.is_file():
                model = tf.keras.models.load_model(model_path)

        eval_res = evaluate_model_on_test(model, x_test, test_y, model_name=model_name)
        all_results.append(eval_res)
        print(
            f"[RESULT] {model_name} -> Acc: {eval_res['Accuracy']:.4f}, "
            f"Prec: {eval_res['Precision']:.4f}, Rec: {eval_res['Recall']:.4f}, F1: {eval_res['F1-Score']:.4f}"
        )

    dataset_summary = {
        "dataset_dir": str(dataset_dir),
        "is_synthetic_demo": is_synthetic,
        "class_counts": class_counts,
        "total_images": int(sum(class_counts.values())),
        "train_count": len(train_paths),
        "val_count": len(val_paths),
        "test_count": len(test_paths),
    }
    save_all_evaluation_results(all_results, dataset_summary)
    print("[INFO] Saved all evaluation results to 'results/'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate Spinal Tumor Classification models.")
    parser.add_argument("--epochs", type=int, default=12, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size")
    parser.add_argument("--force", action="store_true", help="Retrain even if .keras files already exist")
    args = parser.parse_args()
    train_and_evaluate_all(epochs=args.epochs, batch_size=args.batch_size, force_retrain=args.force)
