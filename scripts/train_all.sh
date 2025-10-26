#!/usr/bin/env bash
# Exit if any command fails
set -e

# -------- Feature extraction --------
# Extract mean YAMNet embeddings → data/features/yamnet.parquet
python -m src.infantcry.features.yamnet_embed --in_dir data/processed --out data/features/yamnet.parquet

# Extract frame-wise YAMNet embeddings → data/features/yamnet_frames.npz
python -m src.infantcry.features.yamnet_frames --in_dir data/processed --out data/features/yamnet_frames.npz --max_frames 32

# Extract handcrafted features → data/features/handcrafted.parquet
python -m src.infantcry.features.handcrafted --in_dir data/processed --out data/features/handcrafted.parquet

# -------- Training --------
# Train MLP on YAMNet mean embeddings
python -m src.infantcry.trainers.mlp --features data/features/yamnet.parquet --out checkpoints_mlp

# Train CNN on frame-wise YAMNet embeddings
python -m src.infantcry.trainers.cnn_yamnet --features data/features/yamnet_frames.npz --out checkpoints_cnn_yamnet

# Train Random Forest on handcrafted features
python -m src.infantcry.trainers.rf_handcrafted --features data/features/handcrafted.parquet --out checkpoints_rf
