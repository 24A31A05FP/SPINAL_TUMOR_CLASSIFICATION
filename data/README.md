# Dataset Directory

Place spinal MRI image folders directly under `data/` using the exact three class names:

```text
data/
├── Astrocytoma/
│   ├── img_001.png
│   └── ...
├── Ependymoma/
│   ├── img_001.png
│   └── ...
└── Hemangioblastoma/
    ├── img_001.png
    └── ...
```

Supported image formats: `.jpg`, `.jpeg`, `.png`.

## Synthetic Demonstration Dataset

If no real patient MRI folders are present in `data/`, `train.py` can generate a **clearly labelled synthetic demonstration dataset** under `data/synthetic_demo/` strictly for testing the training, evaluation, and Streamlit prediction pipeline.

**Disclaimer:** Synthetic images are mathematical phantoms for academic demonstration only and **never** represent real patient MRI scans.
