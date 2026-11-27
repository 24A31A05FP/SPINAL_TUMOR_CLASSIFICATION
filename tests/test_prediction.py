"""Unit tests for model loading, prediction, and evaluation helpers."""

import io

import numpy as np
from PIL import Image
import pytest

from src.evaluation import get_model_slug, load_dataset_summary, load_model_comparison
from src.prediction import MODEL_FILE_MAP, get_available_models, load_trained_model, predict_tumor
from src.preprocessing import CLASS_NAMES


def test_get_available_models_keys():
    avail = get_available_models()
    assert set(avail.keys()) == set(MODEL_FILE_MAP.keys())
    assert all(isinstance(v, bool) for v in avail.values())


def test_load_trained_model_invalid_name():
    with pytest.raises(ValueError, match="Unsupported model"):
        load_trained_model("UnknownNet")


def test_load_trained_model_missing_file(tmp_path, monkeypatch):
    missing_path = tmp_path / "missing_cnn.keras"
    monkeypatch.setitem(MODEL_FILE_MAP, "CNN", missing_path)
    with pytest.raises(FileNotFoundError, match="Run 'python train.py'"):
        load_trained_model("CNN")


def test_predict_tumor_with_mock_model():
    class DummyModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 128, 128, 3)
            return np.array([[0.1, 0.7, 0.2]], dtype=np.float32)

    buf = io.BytesIO()
    Image.new("RGB", (100, 100), color=(90, 90, 90)).save(buf, format="PNG")

    result = predict_tumor(buf.getvalue(), model_name="CNN", model=DummyModel())
    assert result["model_name"] == "CNN"
    assert result["predicted_class"] == CLASS_NAMES[1]
    assert result["predicted_index"] == 1
    assert pytest.approx(result["confidence"], rel=1e-4) == 0.7
    assert set(result["probabilities"].keys()) == set(CLASS_NAMES)


def test_evaluation_loaders_and_slug():
    assert get_model_slug("MobileNetV2") == "mobilenetv2"
    comp = load_model_comparison()
    summary = load_dataset_summary()
    if comp is not None:
        assert "Model" in comp.columns
    if summary is not None:
        assert "class_counts" in summary
