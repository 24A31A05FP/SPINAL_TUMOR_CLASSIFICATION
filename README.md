# SPINAL TUMOR CLASSIFICATION USING MACHINE LEARNING

# 🌐 Live Website: [Spinal Tumor Classification – Live Demo](https://spinaltumorclassification-mvd8gckhfa7klowmeb749k.streamlit.app/)

An end-to-end academic deep learning project that classifies spinal MRI images into **Astrocytoma**, **Ependymoma**, and **Hemangioblastoma** using **Custom CNN**, **MobileNetV2**, and **ResNet50**, complete with a **Streamlit** medical AI dashboard.

---

## Problem Statement

Manual interpretation of spinal cord MRI scans to distinguish between intramedullary and intradural tumor subtypes is challenging and time-consuming. Automated deep learning classification can assist researchers and students in studying discriminative imaging patterns across tumor types.

## Objectives

1. Load, validate, resize (`128×128`), and preprocess spinal MRI images consistently.
2. Perform stratified train/validation/test splitting (`70% / 15% / 15%`) without data leakage.
3. Train and compare **Custom CNN**, **MobileNetV2**, and **ResNet50** using `EarlyStopping` and `ModelCheckpoint`.
4. Evaluate all three models on the test set using **Accuracy, Precision, Recall, F1-score, and Confusion Matrices**.
5. Deliver an interactive **Streamlit** dashboard for image upload, tumor prediction, and model comparison.

## Technologies Used

- **Language:** Python 3.10+
- **Deep Learning:** TensorFlow / Keras (Custom CNN, MobileNetV2, ResNet50)
- **Data & Metrics:** NumPy, Pandas, Scikit-learn, Matplotlib
- **Image Processing & Web UI:** Pillow, Streamlit

## Dataset Information

Place your labelled MRI dataset under `data/` with one folder per class:

```text
data/
├── Astrocytoma/
├── Ependymoma/
└── Hemangioblastoma/
```

If no real dataset is present in `data/`, `train.py` generates a **clearly labelled synthetic demonstration dataset** under `data/synthetic_demo/` strictly for testing the pipeline. Synthetic images are **not** real patient MRI scans.

## Methodology & Model Architectures

- **Custom CNN:** 3 convolutional blocks (`32 -> 64 -> 128` filters, `3x3` kernels, `relu`, `same` padding) with `MaxPooling2D`, `GlobalAveragePooling2D`, `Dropout(0.25)`, `Dense(64, relu)`, and `Softmax` output. Input scaled to `[0, 1]`.
- **MobileNetV2 (Transfer Learning):** Pretrained ImageNet backbone (`include_top=False`, with graceful random-init fallback if offline) + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(128, relu)` + `Softmax`. Input scaled via `mobilenet_v2.preprocess_input`.
- **ResNet50 (Transfer Learning):** Pretrained ImageNet backbone (`include_top=False`, with graceful random-init fallback if offline) + `GlobalAveragePooling2D` + `Dropout(0.3)` + `Dense(128, relu)` + `Softmax`. Input scaled via `resnet50.preprocess_input`.

## Project Structure

```text
SPINAL_TUMOR_CLASSIFICATION/
├── app.py                     # Streamlit web dashboard
├── train.py                   # Training & test-set evaluation script
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── .gitignore
├── models/
│   ├── cnn_model.keras
│   ├── mobilenet_model.keras
│   └── resnet50_model.keras
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Validation, resizing, model-specific preprocessing, splits
│   ├── prediction.py          # Reusable model loading & prediction functions
│   └── evaluation.py          # Metrics, confusion matrices, training history plots
├── results/
│   ├── model_comparison.csv
│   ├── classification_reports.json
│   ├── dataset_summary.json
│   ├── confusion_matrices/
│   └── graphs/
├── assets/
│   └── logo.png
├── data/
│   └── README.md
└── tests/
    ├── test_preprocessing.py
    └── test_prediction.py
```

## Installation & How to Run (Windows)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and evaluate all three models (skips already-trained .keras files)
python train.py

# Optional: force retraining all models with custom epochs/batch size
python train.py --epochs 12 --batch-size 16 --force

# 3. Run unit tests
python -m pytest tests/ -v

# 4. Launch the Streamlit application
python -m streamlit run app.py
```

## Screenshots

- **Home & Dataset Overview:** Displays project introduction, tumor categories, and dataset class counts.
- **MRI Image Upload:** Validates `.jpg`, `.jpeg`, `.png` uploads and previews resized dimensions.
- **Tumor Prediction:** Runs CNN, MobileNetV2, or ResNet50 and visualizes class-wise confidence scores.
- **Model Comparison:** Displays `results/model_comparison.csv`, confusion matrices, and accuracy/loss curves.

## Limitations & Future Scope

- **Limitations:** Real-world clinical deployment requires large, multi-center annotated MRI datasets and formal regulatory validation. This academic prototype does not provide medical diagnosis.
- **Future Scope:** Grad-CAM visual explanations, multi-sequence MRI support (T1/T2/FLAIR), and cross-validation ensembles.
