# Import standard libraries for argument parsing and file I/O
import argparse, os, pathlib
# Import numpy and pandas for numerical arrays and tabular storage
import numpy as np, pandas as pd
# Import librosa for audio loading
import librosa
# Import tensorflow and tensorflow_hub for YAMNet
import tensorflow as tf, tensorflow_hub as hub
# Import tqdm for progress bars
from tqdm import tqdm

# Define a function to load labels file from processed data directory
def read_labels(processed_dir:str):
    # Compose path to labels.txt generated during preparation
    p = os.path.join(processed_dir, "labels.txt")
    # Read lines and strip whitespace
    with open(p, "r", encoding="utf-8") as f:
        # Return list of label strings
        return [line.strip() for line in f if line.strip()]

# Define the embedding extractor using YAMNet from TF Hub
def load_yamnet():
    # Load YAMNet model as a KerasLayer
    model = hub.KerasLayer('https://tfhub.dev/google/yamnet/1')
    # Return the layer object (it outputs scores, embeddings, spectrogram)
    return model

# Define the main function to walk processed segments and compute averaged embeddings per segment file
def main():
    # Build the argument parser
    ap = argparse.ArgumentParser(description="Extract YAMNet embeddings for each processed WAV segment.")
    # Input directory of processed data containing label subfolders
    ap.add_argument("--in_dir", required=True, help="Processed data dir from prepare.py")
    # Output path of a parquet file to store embeddings and metadata
    ap.add_argument("--out", default="data/features/yamnet.parquet", help="Output parquet file")
    # Target sample rate expected by YAMNet
    ap.add_argument("--sr", type=int, default=16000, help="Target sample rate")
    # Parse arguments
    args = ap.parse_args()

    # Read the label list from labels.txt
    labels = read_labels(args.in_dir)
    # Map label names to integer ids
    label_to_id = {lab:i for i, lab in enumerate(labels)}
    # Collect all WAV segment paths under label directories
    files = []
    # Walk through label subdirectories
    for lab in labels:
        # Form absolute directory path
        d = os.path.join(args.in_dir, lab)
        # Skip non-existing labels (in case of imbalance after filtering)
        if not os.path.isdir(d):
            # Continue if directory missing
            continue
        # Iterate files in directory
        for fn in os.listdir(d):
            # Keep only WAV segments
            if fn.endswith(".wav"):
                # Append full path and label id
                files.append((os.path.join(d, fn), label_to_id[lab]))

    # Ensure parent folder exists for the output file
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # Load YAMNet KerasLayer once
    yamnet = load_yamnet()

    # Prepare arrays to accumulate features and metadata
    emb_list = []
    lab_list = []
    path_list = []

    # Iterate over files with a progress bar
    for path, lid in tqdm(files, desc="YAMNet", unit="file"):
        # Load the waveform as mono at target sample rate
        y, sr = librosa.load(path, sr=args.sr, mono=True)
        # Convert waveform to TensorFlow tensor with batch dimension
        wav = tf.convert_to_tensor(y, dtype=tf.float32)
        # Add batch dimension for YAMNet
        wav = tf.reshape(wav, [1, -1])
        # Run YAMNet forward pass
        scores, embeddings, spectrogram = yamnet(wav)
        # Average embeddings across time frames to get a single 1024-d vector
        emb = tf.reduce_mean(embeddings, axis=1).numpy()[0]
        # Append results
        emb_list.append(emb)
        lab_list.append(lid)
        path_list.append(path)

    # Build a DataFrame with embeddings and metadata
    df = pd.DataFrame(emb_list)
    # Add label id and path columns
    df["label"] = lab_list
    df["path"] = path_list
    # Write to parquet for efficient storage
    df.to_parquet(args.out, index=False)
    # Print summary
    print(f"Wrote embeddings to {args.out}; shape={df.shape}; labels={len(labels)}")

# Run main when executed
if __name__ == "__main__":
    main()
