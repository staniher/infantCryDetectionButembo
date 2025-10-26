#!/usr/bin/env bash
# Exit on error
set -e

# -------- Evaluate CNN (frames-based) --------
# Evaluate the CNN model using the frames NPZ features
python -m src.infantcry.utils.evaluate \
  --model checkpoints_cnn_yamnet/best.keras \
  --features data/features/yamnet_frames.npz \
  --report_dir reports/cnn_yamnet

# -------- Evaluate MLP (mean embeddings) --------
# Evaluate the MLP model using the parquet features (if supported by your evaluate script)
python -m src.infantcry.utils.evaluate \
  --model checkpoints_mlp/best.keras \
  --features data/features/yamnet.parquet \
  --report_dir reports/mlp

# Note: if your evaluate.py currently supports only NPZ, keep the first block and
# add a dedicated evaluator for parquet-based models if needed.
