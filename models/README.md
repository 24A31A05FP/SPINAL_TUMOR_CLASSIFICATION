# Models Directory

This directory stores the trained TensorFlow / Keras models (`.keras` format) used by `app.py` and `src/prediction.py`:

- `cnn_model.keras` — Custom 3-block Convolutional Neural Network
- `mobilenet_model.keras` — Transfer-learning model based on MobileNetV2
- `resnet50_model.keras` — Transfer-learning model based on ResNet50

## Retraining Models

Run `python train.py` from the project root to train any missing `.keras` model files, or `python train.py --force` to retrain all three models and regenerate evaluation outputs under `results/`.
