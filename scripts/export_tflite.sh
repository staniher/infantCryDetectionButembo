#!/usr/bin/env bash
# Exit on error
set -e

# -------- Export best CNN to TFLite --------
# Convert Keras model to TensorFlow Lite (float16 quantization)
python -m src.infantcry.deploy.tflite_infer \
  --export checkpoints_cnn_yamnet/best.keras \
  --out export/model_float16.tflite \
  --quant float16
