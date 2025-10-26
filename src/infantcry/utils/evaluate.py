# Import argparse for parsing command-line arguments
import argparse, os
# Import numpy and pandas for arrays and tables
import numpy as np, pandas as pd
# Import matplotlib for plots
import matplotlib.pyplot as plt
# Import scikit-learn metrics for evaluation
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, RocCurveDisplay, PrecisionRecallDisplay
# Import TensorFlow to load the Keras model
import tensorflow as tf

# Define a simple function to load features and labels from parquet
def load_features(parquet_path:str):
    # Read parquet into DataFrame
    df = pd.read_parquet(parquet_path)
    # Separate X matrix from label and path columns
    X = df.drop(columns=["label","path"]).values.astype("float32")
    # Extract labels as integers
    y = df["label"].values.astype("int64")
    # Extract file paths for optional error analysis
    p = df["path"].values
    # Return feature matrix, label vector, and paths
    return X, y, p

# Define main function for evaluation
def main():
    # Build argument parser
    ap = argparse.ArgumentParser(description="Evaluate a trained Keras classifier on YAMNet embeddings.")
    # Add required path to Keras model checkpoint
    ap.add_argument("--ckpt", required=True, help="Path to .keras checkpoint")
    # Add required path to embeddings parquet
    ap.add_argument("--features", required=True, help="Parquet with embeddings")
    # Add output directory for reports and plots
    ap.add_argument("--report_dir", default="reports", help="Directory to write evaluation reports")
    # Parse args
    args = ap.parse_args()

    # Ensure output directory exists
    os.makedirs(args.report_dir, exist_ok=True)
    # Load model from disk
    model = tf.keras.models.load_model(args.ckpt)
    # Load feature matrix and label vector
    X, y, paths = load_features(args.features)
    # Predict class probabilities
    probs = model.predict(X, verbose=0)
    # Get predicted class by argmax
    y_pred = probs.argmax(axis=1)

    # Build and save a classification report
    report = classification_report(y, y_pred, output_dict=True)
    pd.DataFrame(report).to_csv(os.path.join(args.report_dir, "classification_report.csv"))
    # Compute and save the confusion matrix
    cm = confusion_matrix(y, y_pred)
    pd.DataFrame(cm).to_csv(os.path.join(args.report_dir, "confusion_matrix.csv"), index=False)

    # Plot ROC and PR curves for each class (if >1)
    n_classes = probs.shape[1]
    # Try to compute macro ROC-AUC if possible
    try:
        roc_auc = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    except Exception as e:
        roc_auc = None

    # Save simple plots
    fig_cm = plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    fig_cm.savefig(os.path.join(args.report_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig_cm)

    # Save a small JSON summary
    summary = {"roc_auc_macro": roc_auc, "n_classes": int(n_classes)}
    with open(os.path.join(args.report_dir, "summary.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(summary, f, indent=2)

    # Print completion message
    print(f"Evaluation complete. Reports in {args.report_dir}")

# Execute
if __name__ == "__main__":
    main()
