"""Model evaluation, confusion matrix generation, and training history plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.preprocessing import CLASS_NAMES

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"
CM_DIR = RESULTS_DIR / "confusion_matrices"
GRAPHS_DIR = RESULTS_DIR / "graphs"
COMPARISON_CSV = RESULTS_DIR / "model_comparison.csv"
DATASET_SUMMARY_JSON = RESULTS_DIR / "dataset_summary.json"
REPORTS_JSON = RESULTS_DIR / "classification_reports.json"

def ensure_result_dirs() -> None:
    """Create output directories for evaluation metrics and plots if they do not exist."""
    for directory in (RESULTS_DIR, CM_DIR, GRAPHS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_model_slug(model_name: str) -> str:
    """Convert a display model name into a lowercase filename-safe slug."""
    return model_name.strip().lower().replace(" ", "_")


def evaluate_model_on_test(
    model: Any,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
) -> Dict[str, Any]:
    """Evaluate a trained model on test data and save its confusion matrix."""
    y_prob = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(CLASS_NAMES))))
    report_dict = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )

    cm_path = CM_DIR / f"{get_model_slug(model_name)}_cm.png"
    save_confusion_matrix_plot(cm, CLASS_NAMES, model_name, cm_path)

    return {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    model_name: str,
    save_path: Path,
) -> None:
    """Render and save a clean confusion matrix PNG."""
    fig, ax = plt.subplots(figsize=(5.5, 4.6), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )

    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    ax.set_title(f"{model_name} — Confusion Matrix")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def save_training_history_plot(history_dict: Dict[str, List[float]], model_name: str) -> Path:
    """Save training & validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)

    epochs = range(1, len(history_dict.get("accuracy", [])) + 1)

    axes[0].plot(epochs, history_dict.get("accuracy", []), label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs, history_dict.get("val_accuracy", []), label="Val Accuracy", marker="o", markersize=3)
    axes[0].set_title(f"{model_name} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_dict.get("loss", []), label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs, history_dict.get("val_loss", []), label="Val Loss", marker="o", markersize=3)
    axes[1].set_title(f"{model_name} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    ensure_result_dirs()
    out_path = GRAPHS_DIR / f"{get_model_slug(model_name)}_history.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_all_evaluation_results(
    results: List[Dict[str, Any]],
    dataset_summary: Dict[str, Any],
) -> None:
    """Persist model comparison CSV, classification reports JSON, and dataset summary JSON."""
    ensure_result_dirs()
    table_rows = [
        {
            "Model": r["Model"],
            "Accuracy": r["Accuracy"],
            "Precision": r["Precision"],
            "Recall": r["Recall"],
            "F1-Score": r["F1-Score"],
        }
        for r in results
    ]
    df = pd.DataFrame(table_rows)
    df.to_csv(COMPARISON_CSV, index=False)

    reports = {r["Model"]: r["classification_report"] for r in results}
    REPORTS_JSON.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    DATASET_SUMMARY_JSON.write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")


def load_model_comparison() -> Optional[pd.DataFrame]:
    """Load saved model comparison CSV if available and valid."""
    if not COMPARISON_CSV.is_file():
        return None
    try:
        return pd.read_csv(COMPARISON_CSV)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return None


def load_dataset_summary() -> Optional[Dict[str, Any]]:
    """Load saved dataset summary JSON if available and valid."""
    if not DATASET_SUMMARY_JSON.is_file():
        return None
    try:
        return json.loads(DATASET_SUMMARY_JSON.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
