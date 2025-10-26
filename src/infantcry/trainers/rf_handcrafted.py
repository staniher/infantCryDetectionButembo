# Import argparse to parse CLI options
import argparse, os, joblib
# Import pandas and numpy for tabular and numerical processing
import pandas as pd, numpy as np
# Import scikit-learn tools for model training and evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Define the main training function
def main():
    # Create an argument parser for CLI usage
    ap = argparse.ArgumentParser(description="Train RandomForest on handcrafted features (not YAMNet).")
    # Add required path to handcrafted parquet file
    ap.add_argument("--features", required=True, help="Path to data/features/handcrafted.parquet")
    # Add output directory for checkpoints and reports
    ap.add_argument("--out", default="checkpoints_rf", help="Output directory")
    # Parse CLI arguments
    args = ap.parse_args()

    # Ensure the output directory exists
    os.makedirs(args.out, exist_ok=True)
    # Load handcrafted features from parquet
    df = pd.read_parquet(args.features)
    # Separate X matrix by dropping label and path columns
    X = df.drop(columns=["label","path"]).values.astype("float32")
    # Extract labels as integer vector
    y = df["label"].values.astype("int64")

    # Split into train/validation sets with class stratification
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Define a strong RandomForest baseline with 500 trees
    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=42)
    # Fit the RandomForest on training data
    rf.fit(X_tr, y_tr)

    # Predict on validation data for evaluation
    y_pred = rf.predict(X_va)
    # Build a classification report as a dict
    rep = classification_report(y_va, y_pred, output_dict=True)
    # Build a confusion matrix
    cm  = confusion_matrix(y_va, y_pred)

    # Save the trained RF model to disk
    joblib.dump(rf, os.path.join(args.out, "rf_handcrafted.joblib"))
    # Save the classification report to CSV
    pd.DataFrame(rep).to_csv(os.path.join(args.out, "classification_report.csv"))
    # Save the confusion matrix to CSV
    pd.DataFrame(cm).to_csv(os.path.join(args.out, "confusion_matrix.csv"), index=False)

    # Print a short completion message
    print("RF (handcrafted) training done →", os.path.join(args.out, "rf_handcrafted.joblib"))

# Run main when executed as a script
if __name__ == "__main__":
    main()
