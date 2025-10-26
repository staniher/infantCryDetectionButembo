# Import TensorFlow and Keras components for building the classifier head
import tensorflow as tf
# Import typing for type hints
from typing import Tuple

# Define a function that creates a lightweight MLP classifier on top of YAMNet embeddings
def build_classifier(input_dim:int, num_classes:int) -> tf.keras.Model:
    # Define the input layer for the embedding vector
    inp = tf.keras.Input(shape=(input_dim,), name="embedding")
    # Apply dropout for regularization
    x = tf.keras.layers.Dropout(0.2)(inp)
    # Add a dense hidden layer with GELU activation for non-linearity
    x = tf.keras.layers.Dense(256, activation="gelu")(x)
    # Add batch normalization to stabilize training
    x = tf.keras.layers.BatchNormalization()(x)
    # Apply dropout again to reduce overfitting
    x = tf.keras.layers.Dropout(0.3)(x)
    # Add another dense hidden layer
    x = tf.keras.layers.Dense(128, activation="gelu")(x)
    # Add batch normalization
    x = tf.keras.layers.BatchNormalization()(x)
    # Final classification layer with softmax to produce class probabilities
    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="probs")(x)
    # Build and return the Keras model
    model = tf.keras.Model(inp, out, name="yamnet_mlp_head")
    # Return the constructed model
    return model
