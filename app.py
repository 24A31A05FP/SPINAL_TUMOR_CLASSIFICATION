"""Streamlit Web Application: Spinal Tumor Classification Using Machine Learning."""

import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
import streamlit as st

from src.evaluation import (
    CM_DIR,
    GRAPHS_DIR,
    get_model_slug,
    load_dataset_summary,
    load_model_comparison,
)
from src.prediction import (
    MODEL_FILE_MAP,
    get_available_models,
    load_trained_model,
    predict_tumor,
)
from src.preprocessing import (
    ALLOWED_EXTENSIONS,
    CLASS_NAMES,
    IMAGE_SIZE,
    discover_dataset_dir,
    validate_image_file,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODEL_NAMES = list(MODEL_FILE_MAP.keys())

st.set_page_config(
    page_title="Spinal Tumor Classification Using Machine Learning",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_dashboard_styles() -> None:
    """Apply custom dark medical-dashboard styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0B1120;
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1E293B;
        }
        .med-card {
            background: linear-gradient(145deg, #111827, #0F172A);
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
        }
        .badge-ok {
            display: inline-block;
            background: rgba(16, 185, 129, 0.15);
            color: #34D399;
            border: 1px solid rgba(52, 211, 153, 0.4);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .badge-warn {
            display: inline-block;
            background: rgba(245, 158, 11, 0.15);
            color: #FBBF24;
            border: 1px solid rgba(251, 191, 36, 0.4);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_cached_model(model_name: str):
    """Load and cache a trained Keras model so repeated predictions stay fast."""
    return load_trained_model(model_name)


def render_sidebar() -> str:
    """Render sidebar navigation and model availability status."""
    with st.sidebar:
        logo_path = ASSETS_DIR / "logo.png"
        if logo_path.is_file():
            st.image(str(logo_path), use_container_width=True)

        st.markdown("## 🩺 Navigation")
        section = st.radio(
            "Go to section",
            ["Home", "MRI Image Upload", "Tumor Prediction", "Model Comparison", "About"],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Model Weights Status**")
        for model_name, is_ready in get_available_models().items():
            badge_class = "badge-ok" if is_ready else "badge-warn"
            status_label = "Ready" if is_ready else "Not Trained"
            st.markdown(
                f"<div style='margin-bottom:0.35rem;'>{model_name}: "
                f"<span class='{badge_class}'>{status_label}</span></div>",
                unsafe_allow_html=True,
            )

        st.divider()
        st.caption(
            "Academic demonstration only. This tool does not provide clinical or medical diagnosis."
        )
    return section


def render_home() -> None:
    """Render the Home overview page."""
    st.title("Spinal Tumor Classification Using Machine Learning")
    st.markdown(
        "<div class='med-card'>"
        "<h4>Project Introduction</h4>"
        "<p>Spinal cord tumors require accurate subtype identification from MRI scans to support "
        "timely clinical decision-making. This deep learning application classifies spinal MRI images "
        "into three major tumor categories using a <b>Custom CNN</b>, <b>MobileNetV2</b>, and "
        "<b>ResNet50</b>, providing side-by-side model evaluation and an interactive prediction dashboard.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    col_obj, col_tech = st.columns(2)
    with col_obj:
        st.markdown(
            "<div class='med-card'>"
            "<h4>Objectives</h4>"
            "<ul>"
            "<li>Load, validate, resize (128×128), and normalize spinal MRI images.</li>"
            "<li>Train and compare Custom CNN, MobileNetV2, and ResNet50 using stratified splits.</li>"
            "<li>Evaluate models with Accuracy, Precision, Recall, F1-score, and confusion matrices.</li>"
            "<li>Provide an intuitive Streamlit interface for real-time image upload and prediction.</li>"
            "</ul>"
            "</div>",
            unsafe_allow_html=True,
        )
    with col_tech:
        st.markdown(
            "<div class='med-card'>"
            "<h4>Technologies Used</h4>"
            "<ul>"
            "<li><b>Deep Learning:</b> TensorFlow / Keras (CNN, MobileNetV2, ResNet50)</li>"
            "<li><b>Data & Metrics:</b> NumPy, Pandas, Scikit-learn, Matplotlib</li>"
            "<li><b>Image Processing & UI:</b> Pillow, Streamlit</li>"
            "</ul>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.subheader("Three Target Tumor Categories")
    tumor_cards = [
        (
            "1. Astrocytoma",
            "Infiltrative intramedullary glial tumor arising from astrocytes within the spinal cord.",
        ),
        (
            "2. Ependymoma",
            "Well-circumscribed intramedullary tumor originating from ependymal cells lining the central canal.",
        ),
        (
            "3. Hemangioblastoma",
            "Highly vascular tumor often presenting as a well-defined enhancing nodule.",
        ),
    ]
    for col, (title, desc) in zip(st.columns(3), tumor_cards):
        with col:
            st.markdown(
                f"<div class='med-card'><h4>{title}</h4><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )

    ds_summary = load_dataset_summary()
    if ds_summary:
        st.subheader("Dataset Overview")
        if ds_summary.get("is_synthetic_demo"):
            st.warning(
                "⚠️ **Synthetic Demonstration Dataset Active:** The current dataset in "
                "`data/synthetic_demo/` is generated strictly for testing and demonstration — "
                "not real patient MRI scans."
            )
        counts = ds_summary.get("class_counts", {})
        if counts:
            st.bar_chart(counts)
            st.caption(
                f"Total images: {ds_summary.get('total_images', 0)} | "
                f"Train: {ds_summary.get('train_count', 0)} | "
                f"Validation: {ds_summary.get('val_count', 0)} | "
                f"Test: {ds_summary.get('test_count', 0)}"
            )


def _store_uploaded_image(raw_bytes: bytes, file_name: str, is_synthetic: bool) -> None:
    """Save the active image in session state and clear any previous prediction."""
    prev_name = st.session_state.get("uploaded_image_name")
    prev_bytes = st.session_state.get("uploaded_image_bytes")
    if prev_name != file_name or prev_bytes != raw_bytes:
        st.session_state.pop("last_prediction", None)

    st.session_state["uploaded_image_bytes"] = raw_bytes
    st.session_state["uploaded_image_name"] = file_name
    st.session_state["is_synthetic_sample"] = is_synthetic


def render_upload_page() -> None:
    """Render the MRI Image Upload page."""
    st.title("MRI Image Upload")
    st.write("Upload a spinal MRI image in **JPG**, **JPEG**, or **PNG** format.")

    uploaded = st.file_uploader(
        "Choose an MRI image file",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        is_valid, msg = validate_image_file(uploaded.name, raw_bytes)
        if not is_valid:
            st.error(f"Invalid upload: {msg}")
        else:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as opened:
                    img = opened.convert("RGB")
            except Exception as exc:
                st.error(f"Could not read uploaded image: {exc}")
            else:
                _store_uploaded_image(raw_bytes, uploaded.name, is_synthetic=False)
                st.success(f"Loaded `{uploaded.name}` successfully.")

                col_preview, col_details = st.columns([1, 1])
                with col_preview:
                    st.image(img, caption=f"Uploaded MRI: {uploaded.name}", width=320)
                with col_details:
                    st.markdown(
                        f"""
                        <div class='med-card'>
                        <h4>Image Details</h4>
                        <p><b>File Name:</b> {uploaded.name}<br/>
                        <b>Original Size:</b> {img.size[0]} × {img.size[1]} px<br/>
                        <b>Model Input Size:</b> {IMAGE_SIZE[0]} × {IMAGE_SIZE[1]} px (RGB)</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.divider()
    st.subheader("Or Load a Synthetic Demonstration Sample (Testing Only)")
    ds_dir, is_synth = discover_dataset_dir()
    if is_synth and all((ds_dir / cls_name).is_dir() for cls_name in CLASS_NAMES):
        sample_class = st.selectbox("Select Synthetic Sample Class", CLASS_NAMES)
        if st.button("Load Synthetic Sample Image"):
            class_dir = ds_dir / sample_class
            class_files = sorted(
                p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
            )
            if not class_files:
                st.warning(f"No synthetic sample images found in `{class_dir}`.")
            else:
                sample_path = class_files[0]
                raw_bytes = sample_path.read_bytes()
                _store_uploaded_image(raw_bytes, sample_path.name, is_synthetic=True)
                st.warning("⚠️ Loaded **synthetic demonstration image** (not a real patient MRI scan).")
                with Image.open(io.BytesIO(raw_bytes)) as sample_img:
                    st.image(sample_img.convert("RGB"), caption=sample_path.name, width=256)
    else:
        st.info("Run `python train.py` to generate the synthetic demonstration dataset if needed.")


def render_prediction_page() -> None:
    """Render the Tumor Prediction page."""
    st.title("Tumor Prediction")

    raw_bytes = st.session_state.get("uploaded_image_bytes")
    img_name = st.session_state.get("uploaded_image_name", "Uploaded Image")
    is_synth_sample = st.session_state.get("is_synthetic_sample", False)

    if raw_bytes is None:
        st.info("Please upload an MRI image in the **MRI Image Upload** section first.")
        return

    if is_synth_sample:
        st.warning("⚠️ **Synthetic Demonstration Image** — Not a real patient MRI scan.")

    col_img, col_ctrl = st.columns([1, 2])
    with col_img:
        with Image.open(io.BytesIO(raw_bytes)) as preview_img:
            st.image(preview_img.convert("RGB"), caption=img_name, width=260)

    with col_ctrl:
        selected_model = st.selectbox("Select Deep Learning Model", MODEL_NAMES)
        if st.button("Predict Tumor Category", type="primary"):
            try:
                with st.spinner(f"Running {selected_model} inference..."):
                    cached_model = get_cached_model(selected_model)
                    result = predict_tumor(raw_bytes, model_name=selected_model, model=cached_model)
                st.session_state["last_prediction"] = result
            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Prediction error: {exc}")

    pred = st.session_state.get("last_prediction")
    if pred is not None:
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Model Used", pred["model_name"])
        m2.metric("Predicted Tumor Class", pred["predicted_class"])
        m3.metric("Confidence", f"{pred['confidence'] * 100:.2f}%")

        st.subheader("Class-wise Prediction Probabilities")
        prob_df = pd.DataFrame(
            {
                "Tumor Category": list(pred["probabilities"].keys()),
                "Probability (%)": [round(v * 100, 2) for v in pred["probabilities"].values()],
            }
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(7, 3.2), facecolor="#0B1120")
        ax.set_facecolor("#0B1120")
        colors = ["#38BDF8", "#FACC15", "#F43F5E"]
        bars = ax.barh(prob_df["Tumor Category"], prob_df["Probability (%)"], color=colors)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Confidence (%)", color="#E2E8F0")
        ax.set_title(f"{pred['model_name']} Confidence Distribution", color="#F8FAFC")
        ax.tick_params(colors="#E2E8F0")
        for bar, val in zip(bars, prob_df["Probability (%)"]):
            ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", color="#F8FAFC")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)

        st.caption("Disclaimer: Output is for academic research/demonstration only, not a medical diagnosis.")


def render_comparison_page() -> None:
    """Render the Model Comparison page."""
    st.title("Model Comparison")
    comp_df = load_model_comparison()

    if comp_df is None or comp_df.empty:
        st.warning(
            "No evaluation results found in `results/model_comparison.csv`. "
            "Run `python train.py` to train and evaluate CNN, MobileNetV2, and ResNet50."
        )
        return

    ds_summary = load_dataset_summary()
    if ds_summary and ds_summary.get("is_synthetic_demo"):
        st.warning(
            "⚠️ Metrics below were computed on the held-out test split of the **synthetic demonstration "
            "dataset** (`data/synthetic_demo/`), not real patient MRI scans."
        )

    st.subheader("Test Set Performance Table")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Metric Comparison Chart")
    metric_cols = [col for col in ["Accuracy", "Precision", "Recall", "F1-Score"] if col in comp_df.columns]
    if "Model" in comp_df.columns and metric_cols:
        chart_df = comp_df.set_index("Model")[metric_cols]
        st.bar_chart(chart_df)

    st.subheader("Confusion Matrices")
    cm_cols = st.columns(len(MODEL_NAMES))
    for col, model_name in zip(cm_cols, MODEL_NAMES):
        cm_path = CM_DIR / f"{get_model_slug(model_name)}_cm.png"
        with col:
            if cm_path.is_file():
                st.image(str(cm_path), caption=f"{model_name} Confusion Matrix", use_container_width=True)
            else:
                st.info(f"{model_name} confusion matrix not found.")

    st.subheader("Training & Validation Accuracy / Loss Curves")
    for model_name in MODEL_NAMES:
        hist_path = GRAPHS_DIR / f"{get_model_slug(model_name)}_history.png"
        if hist_path.is_file():
            st.image(str(hist_path), caption=f"{model_name} Training History", use_container_width=True)


def render_about_page() -> None:
    """Render the About page."""
    st.title("About This Project")
    st.markdown(
        """
        <div class='med-card'>
        <h4>Project Overview</h4>
        <p><b>Spinal Tumor Classification Using Machine Learning</b> is an academic deep learning
        system that compares a Custom Convolutional Neural Network (CNN) against two transfer-learning
        architectures (MobileNetV2 and ResNet50) for classifying spinal MRI images into Astrocytoma,
        Ependymoma, and Hemangioblastoma.</p>
        </div>

        <div class='med-card'>
        <h4>Methodology</h4>
        <ol>
            <li><b>Data Preparation:</b> Images are resized to 128×128 RGB and split into stratified
            training (70%), validation (15%), and testing (15%) sets to prevent data leakage.</li>
            <li><b>Model-Specific Preprocessing:</b> Custom CNN uses [0, 1] scaling; MobileNetV2 uses
            [-1, 1] scaling; ResNet50 uses Caffe-style channel zero-centering — applied identically
            during training and inference.</li>
            <li><b>Training & Callbacks:</b> Models are trained with Adam, EarlyStopping, and
            ModelCheckpoint, saving the best weights in <code>.keras</code> format.</li>
            <li><b>Evaluation:</b> Held-out test evaluation computes Accuracy, Precision, Recall,
            F1-score, and confusion matrices.</li>
        </ol>
        </div>

        <div class='med-card'>
        <h4>Advantages, Limitations & Future Scope</h4>
        <ul>
            <li><b>Advantages:</b> Modular architecture, reproducible stratified splits, consistent
            preprocessing, and multi-model comparison in an interactive web dashboard.</li>
            <li><b>Limitations:</b> Requires large, clinically annotated multi-center MRI datasets for
            real-world generalization; synthetic demo images cannot replace clinical validation.</li>
            <li><b>Future Scope:</b> Multi-sequence MRI fusion (T1c + T2), Grad-CAM explainability
            heatmaps, and prospective clinical validation.</li>
        </ul>
        <p><b>Medical Disclaimer:</b> This software is intended strictly for academic demonstration
        and research purposes and does not provide medical diagnosis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit application."""
    apply_dashboard_styles()
    section = render_sidebar()

    page_handlers = {
        "Home": render_home,
        "MRI Image Upload": render_upload_page,
        "Tumor Prediction": render_prediction_page,
        "Model Comparison": render_comparison_page,
        "About": render_about_page,
    }
    page_handlers[section]()


if __name__ == "__main__":
    main()
