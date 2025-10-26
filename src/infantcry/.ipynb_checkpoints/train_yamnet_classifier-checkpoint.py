# Import modules for argument parsing and essential libraries
import argparse, os
# Import pandas and numpy for data handling
import pandas as pd, numpy as np
# Import TensorFlow and callbacks for training
import tensorflow as tf
# Import the classifier head
from infantcry.models.keras_head import build_classifier
# Import sklearn utilities for splitting and metrics
from sklearn.model_selection import train_test_split

# Define the main training routine
def main():
    # Build the argument parser
    ap = argparse.ArgumentParser(description="Train YAMNet-embedding classifier (Keras).")
    # Add required argument for the embeddings parquet path
    ap.add_argument("--features", required=True, help="Parquet file with YAMNet embeddings")
    # Add optional argument for output directory where checkpoints and logs will be stored
    ap.add_argument("--out", default="checkpoints", help="Output directory for checkpoints")
    # Parse arguments
    args = ap.parse_args()

    # Ensure output directory exists
    os.makedirs(args.out, exist_ok=True)
    # Read embeddings parquet file
    df = pd.read_parquet(args.features)
    # Separate features (all numeric columns except 'label' and 'path')
    X = df.drop(columns=["label","path"]).values.astype("float32")
    # Extract labels
    y = df["label"].values.astype("int64")
    # Infer number of classes from unique labels
    num_classes = int(df["label"].nunique())
    # Convert labels to one-hot encoding for softmax training
    y_cat = tf.keras.utils.to_categorical(y, num_classes=num_classes)

    # Split a validation set from the features (if not already split)
    X_tr, X_va, y_tr, y_va = train_test_split(X, y_cat, test_size=0.15, stratify=y, random_state=42)

    # Build the classifier model
    model = build_classifier(input_dim=X.shape[1], num_classes=num_classes)
    # Compile model with Adam optimizer and categorical crossentropy loss
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    # Define callbacks for early stopping and best checkpoint saving
    cbs = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.ModelCheckpoint(os.path.join(args.out, "best.keras"), save_best_only=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, monitor="val_loss")
    ]

    # Train the model
    history = model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=50, batch_size=64, verbose=2, callbacks=cbs)

    # Save the final model (for reference)
    model.save(os.path.join(args.out, "last.keras"))
    # Print summary stats
    best_val = max(history.history.get("val_accuracy", [0.0]))
    print(f"Training complete. Best val acc: {best_val:.4f}")

# Execute script
if __name__ == "__main__":
    main()
