# Import required libraries for argument parsing, OS operations, and typing
import argparse
# Import os and pathlib to handle file paths and directories
import os, pathlib
# Import soundfile to read/write WAV/FLAC files
import soundfile as sf
# Import numpy for numerical operations
import numpy as np
# Import librosa for audio loading and resampling
import librosa
# Import json to write simple metadata files if needed
import json
# Import yaml to read global configuration
import yaml
# Import random for deterministic shuffling
import random
# Import sklearn utilities for creating stratified splits
from sklearn.model_selection import train_test_split

# Define a helper function to read YAML configuration
def read_cfg(path:str):
    # Open and parse the YAML configuration file
    with open(path, "r", encoding="utf-8") as f:
        # Load YAML content into a Python dictionary
        return yaml.safe_load(f)

# Define a function to list audio files recursively
def list_audio(folder:str):
    # Initialize a list to store file paths
    out = []
    # Walk through directory tree
    for root, _, files in os.walk(folder):
        # Iterate over files in each directory
        for fn in files:
            # Consider common audio extensions
            if fn.lower().endswith((".wav",".flac",".mp3",".ogg",".m4a")):
                # Append the full path to the results
                out.append(os.path.join(root, fn))
    # Return the collected audio paths
    return sorted(out)

# Define a function to segment an audio array into overlapping chunks
def segment_audio(y:np.ndarray, sr:int, segment_s:float, overlap:float=0.5):
    # Compute number of samples per segment
    seg_len = int(segment_s * sr)
    # Compute stride based on desired overlap
    step = int(seg_len * (1.0 - overlap))
    # Guard against zero step
    step = max(1, step)
    # Initialize list of segments
    segments = []
    # Slide a window over the waveform
    for start in range(0, max(1, len(y)-seg_len+1), step):
        # Extract the window
        seg = y[start:start+seg_len]
        # If last segment is short, pad with zeros
        if len(seg) < seg_len:
            # Create padding
            pad = np.zeros(seg_len - len(seg), dtype=seg.dtype)
            # Concatenate segment and padding
            seg = np.concatenate([seg, pad], axis=0)
        # Append segment to results
        segments.append(seg)
    # Return the segments as a list
    return segments

# Define the main function for data preparation
def main():
    # Create the argument parser
    parser = argparse.ArgumentParser(description="Prepare audio: validate, resample, segment, and split.")
    # Raw directory containing original files downloaded from Kaggle
    parser.add_argument("--raw_dir", required=True, help="Input dir with raw audio")
    # Output directory for processed data
    parser.add_argument("--out_dir", default="data/processed", help="Output dir")
    # Path to project configuration
    parser.add_argument("--config", default="config.yaml", help="Config YAML")
    # Fraction of data reserved for validation
    parser.add_argument("--val_size", type=float, default=0.15, help="Validation size fraction")
    # Fraction of data reserved for test
    parser.add_argument("--test_size", type=float, default=0.15, help="Test size fraction")
    # Overlap fraction for segments
    parser.add_argument("--overlap", type=float, default=0.5, help="Segment overlap fraction [0-1)")
    # Parse command line args
    args = parser.parse_args()

    # Load configuration dictionary
    cfg = read_cfg(args.config)
    # Extract key parameters
    sr = int(cfg.get("sample_rate", 16000))
    # Extract segment length in seconds
    segment_s = float(cfg.get("segment_seconds", 0.8))
    # Ensure output directories exist
    os.makedirs(args.out_dir, exist_ok=True)

    # Attempt to infer labels from directory names under raw_dir
    # Expected structure: raw_dir/<label>/*.wav
    labels = sorted([d.name for d in pathlib.Path(args.raw_dir).iterdir() if d.is_dir()])
    # Fallback to labels from config if directories not found
    if not labels:
        labels = list(cfg.get("labels", ["pleurs","autres"]))
    # Map label name to integer id
    label_to_id = {lab:i for i,lab in enumerate(labels)}
    # Create lists for features and targets (paths will be written)
    examples = []

    # Iterate over each label folder
    for lab in labels:
        # Compute folder path for the label
        dpath = os.path.join(args.raw_dir, lab)
        # Skip if folder does not exist
        if not os.path.isdir(dpath):
            # Continue to next label if missing
            continue
        # List all audio files for this label
        files = list_audio(dpath)
        # Process each file
        for f in files:
            # Load audio with librosa at target sampling rate
            y, sr_in = librosa.load(f, sr=sr, mono=True)
            # Segment the audio into fixed windows
            segs = segment_audio(y, sr=sr, segment_s=segment_s, overlap=args.overlap)
            # Write each segment as a standard WAV for downstream pipelines
            for j, s in enumerate(segs):
                # Build relative output path
                rel = os.path.join(lab, f"{pathlib.Path(f).stem}_seg{j:04d}.wav")
                # Build absolute output path
                outp = os.path.join(args.out_dir, rel)
                # Ensure parent folder exists
                os.makedirs(os.path.dirname(outp), exist_ok=True)
                # Save WAV segment with soundfile
                sf.write(outp, s, sr)
                # Append record to examples list
                examples.append((outp, label_to_id[lab]))

    # If raw_dir was not organized by label folders, try to guess label from filename suffix
    if not examples:
        # List all audio in raw_dir
        files = list_audio(args.raw_dir)
        # Assume CSV or filename contains _<label>.wav; keep it simple for now
        for f in files:
            # Lowercase the filename
            base = pathlib.Path(f).stem.lower()
            # Try to assign label by substring match
            assigned = None
            for lab in labels:
                if lab.lower() in base:
                    assigned = lab
                    break
            # Skip if nothing detected
            if assigned is None:
                continue
            # Load and process same as above
            y, sr_in = librosa.load(f, sr=sr, mono=True)
            segs = segment_audio(y, sr=sr, segment_s=segment_s, overlap=args.overlap)
            for j, s in enumerate(segs):
                rel = os.path.join(assigned, f"{pathlib.Path(f).stem}_seg{j:04d}.wav")
                outp = os.path.join(args.out_dir, rel)
                os.makedirs(os.path.dirname(outp), exist_ok=True)
                sf.write(outp, s, sr)
                examples.append((outp, label_to_id[assigned]))

    # Convert list of (path, label_id) to numpy arrays
    paths = np.array([e[0] for e in examples])
    # Build targets array
    targets = np.array([e[1] for e in examples], dtype=np.int64)

    # Create stratified train/val/test splits
    p_train, p_tmp, y_train, y_tmp = train_test_split(paths, targets, test_size=args.val_size+args.test_size, stratify=targets, random_state=cfg.get("seed",42))
    # Compute normalized val fraction relative to tmp
    val_rel = args.val_size / (args.val_size + args.test_size + 1e-8)
    # Split tmp into val and test
    p_val, p_test, y_val, y_test = train_test_split(p_tmp, y_tmp, test_size=1.0 - val_rel, stratify=y_tmp, random_state=cfg.get("seed",42))

    # Save split file lists for reproducibility
    split_dir = os.path.join(args.out_dir, "_splits")
    os.makedirs(split_dir, exist_ok=True)
    # Write text files listing paths and labels
    np.savetxt(os.path.join(split_dir, "train_paths.txt"), p_train, fmt="%s")
    np.savetxt(os.path.join(split_dir, "train_labels.txt"), y_train, fmt="%d")
    np.savetxt(os.path.join(split_dir, "val_paths.txt"), p_val, fmt="%s")
    np.savetxt(os.path.join(split_dir, "val_labels.txt"), y_val, fmt="%d")
    np.savetxt(os.path.join(split_dir, "test_paths.txt"), p_test, fmt="%s")
    np.savetxt(os.path.join(split_dir, "test_labels.txt"), y_test, fmt="%d")

    # Save a labels.txt file for deployment
    with open(os.path.join(args.out_dir, "labels.txt"), "w", encoding="utf-8") as f:
        # Write each label on its own line
        for lab in labels:
            f.write(lab + "\n")

    # Print dataset statistics
    print(f"Prepared data in {args.out_dir}")
    print(f"Labels: {labels}")
    print(f"Train/Val/Test sizes: {len(p_train)}/{len(p_val)}/{len(p_test)}")

# Run main if executed as script
if __name__ == "__main__":
    main()
