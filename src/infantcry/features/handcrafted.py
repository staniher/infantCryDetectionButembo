# Import argparse to parse CLI arguments
import argparse, os
# Import numpy and pandas for numerical arrays and tables
import numpy as np, pandas as pd
# Import librosa for audio I/O and feature extraction
import librosa
# Import tqdm for progress bars
from tqdm import tqdm

# Define a helper to read label names from processed dir
def read_labels(processed_dir: str):
    # Compose path to labels.txt created by prepare.py
    p = os.path.join(processed_dir, "labels.txt")
    # Read non-empty lines to build label list
    with open(p, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

# Define an iterator over WAV segments under label subfolders
def iter_wavs(processed_dir: str, labels: list):
    # Loop through labels in order
    for lab_idx, lab in enumerate(labels):
        # Build absolute path to label directory
        d = os.path.join(processed_dir, lab)
        # Skip if directory does not exist
        if not os.path.isdir(d):
            continue
        # Iterate all files under this directory
        for fn in os.listdir(d):
            # Keep only WAV segments
            if fn.lower().endswith(".wav"):
                # Yield file path and numeric label id
                yield os.path.join(d, fn), lab_idx

# Define a function that computes handcrafted features for one waveform
def compute_features(y: np.ndarray, sr: int) -> dict:
    # Ensure float32 dtype for consistency
    y = y.astype(np.float32)
    # Compute 13 MFCC coefficients across frames
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    # Initialize feature dict
    feats = {}
    # Aggregate MFCC stats (mean and std) per coefficient
    for i in range(mfcc.shape[0]):
        feats[f"mfcc{i+1}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc{i+1}_std"]  = float(np.std(mfcc[i]))
    # Compute zero-crossing rate and take mean
    zcr = librosa.feature.zero_crossing_rate(y=y)
    feats["zcr_mean"] = float(np.mean(zcr))
    # Compute spectral centroid and take mean/std
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)
    feats["spec_centroid_mean"] = float(np.mean(sc))
    feats["spec_centroid_std"]  = float(np.std(sc))
    # Compute spectral bandwidth and take mean/std
    sb = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    feats["spec_bw_mean"] = float(np.mean(sb))
    feats["spec_bw_std"]  = float(np.std(sb))
    # Compute spectral rolloff (85%) and take mean/std
    ro = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)
    feats["spec_rolloff_mean"] = float(np.mean(ro))
    feats["spec_rolloff_std"]  = float(np.std(ro))
    # Compute RMS energy and take mean/std
    rms = librosa.feature.rms(y=y)
    feats["rms_mean"] = float(np.mean(rms))
    feats["rms_std"]  = float(np.std(rms))
    # Return the feature dictionary
    return feats

# Define the CLI entry point
def main():
    # Create the argument parser
    ap = argparse.ArgumentParser(description="Extract handcrafted audio features for Random Forest.")
    # Add input processed directory argument
    ap.add_argument("--in_dir", required=True, help="Processed data dir (segments under label folders)")
    # Add output parquet path argument
    ap.add_argument("--out", default="data/features/handcrafted.parquet", help="Output parquet file")
    # Add target sample rate argument (must match prepare.py)
    ap.add_argument("--sr", type=int, default=16000, help="Sample rate")
    # Parse CLI arguments
    args = ap.parse_args()

    # Read label names from processed directory
    labels = read_labels(args.in_dir)
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Initialize a list to accumulate per-file feature rows
    rows = []
    # Iterate over all WAV segments with their label ids
    for path, lid in tqdm(list(iter_wavs(args.in_dir, labels)), desc="Handcrafted", unit="file"):
        # Load audio as mono with target sample rate
        y, sr = librosa.load(path, sr=args.sr, mono=True)
        # Compute handcrafted features for this waveform
        feats = compute_features(y, sr)
        # Attach numeric label id and original path
        feats["label"] = int(lid)
        feats["path"]  = path
        # Append row to list
        rows.append(feats)

    # Convert list of dicts into a DataFrame
    df = pd.DataFrame(rows)
    # Write DataFrame to parquet file
    df.to_parquet(args.out, index=False)
    # Print a short summary to stdout
    print(f"Wrote {args.out} with shape={df.shape} and labels={labels}")

# Execute main when the script is run directly
if __name__ == "__main__":
    main()
