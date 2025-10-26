# Import argparse for CLI usage
import argparse, os
# Import numpy for loading NPZ arrays
import numpy as np
# Import TensorFlow / Keras for model building and training
import tensorflow as tf
# Import train/val split utility
from sklearn.model_selection import train_test_split

# Build a small Conv1D classifier over YAMNet frame embeddings
def build_conv1d_head(max_frames: int, emb_dim: int, n_classes: int) -> tf.keras.Model:
    # Define input as [time, embedding_dim]
    inp = tf.keras.Input(shape=(max_frames, emb_dim), name="yamnet_frames")
    # Temporal convolution block
    x = tf.keras.layers.Conv1D(256, 3, padding="same", activation="gelu")(inp)
    # Batch normalization for stability
    x = tf.keras.layers.BatchNormalization()(x)
    # Dropout for regularization
    x = tf.keras.layers.Dropout(0.3)(x)
    # Second convolution block
    x = tf.keras.layers.Conv1D(128, 3, padding="same", activation="gelu")(x)
    # Batch normalization
    x = tf.keras.layers.BatchNormalization()(x)
    # Dropout
    x = tf.keras.layers.Dropout(0.3)(x)
    # Global average pooling across time
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    # Final classification layer
    out = tf.keras.layers.Dense(n_classes, activation="softmax", name="probs")(x)
    # Build and return model
    return tf.keras.Model(inp, out, name="cnn_over_yamnet_frames")

# Main training function
def main():
    # Create argument parser
    ap = argparse.ArgumentParser(description="Train Conv1D on per-frame YAMNet embeddings.")
    # Path to NPZ produced by yamnet_frames.py
    ap.add_argument("--features", required=True, help="Path to data/features/yamnet_frames.npz")
    # Output directory for checkpoints and logs
    ap.add_argument("--out", default="checkpoints_cnn_yamnet", help="Output directory")
    # Parse CLI args
    args = ap.parse_args()

    # Ensure output directory exists
    os.makedirs(args.out, exist_ok=True)
    # Load NPZ with X, y, labels
    data = np.load(args.features, allow_pickle=True)
    X, y = data["X"], data["y"]
    # Compute number of classes from y
    n_classes = int(np.max(y)) + 1
    # One-hot encode labels
    y_cat = tf.keras.utils.to_categorical(y, num_classes=n_classes)

    # Split into train/val with stratification
    X_tr, X_va, y_tr, y_va = train_test_split(X, y_cat, test_size=0.15, stratify=y, random_state=42)
    # Infer shape parameters
    max_frames, emb_dim = X.shape[1], X.shape[2]
    # Build the Conv1D model
    model = build_conv1d_head(max_frames, emb_dim, n_classes)
    # Compile with Adam and cross-entropy
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    # Prepare callbacks (ES, best checkpoint, LR scheduler)
    cbs = [
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.ModelCheckpoint(os.path.join(args.out, "best.keras"), save_best_only=True, monitor="val_accuracy", mode="max"),
        tf.keras.callbacks.ReduceLROnPlateau(patience=4, factor=0.5, monitor="val_loss"),
    ]
    # Train for up to 50 epochs
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=50, batch_size=32, verbose=2, callbacks=cbs)
    # Save final model
    model.save(os.path.join(args.out, "last.keras"))
    # Print completion
    print("CNN+YAMNet training complete.")

# Execute when run as a script
if __name__ == "__main__":
    main()
