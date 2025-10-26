# Import numpy to create random inputs
import numpy as np
# Import TensorFlow to build and run the models
import tensorflow as tf
# Import the Keras head builder from our project
from infantcry.models.keras_head import build_classifier

# Define a smoke test for the MLP classifier head with YAMNet embeddings
def test_mlp_head_forward_pass():
    # Define input dimension for YAMNet mean embeddings (1024)
    input_dim = 1024
    # Define number of classes (binary cry vs non_cry)
    num_classes = 2
    # Build the classifier model
    model = build_classifier(input_dim=input_dim, num_classes=num_classes)
    # Create a batch of random embeddings [B, 1024]
    x = np.random.randn(8, input_dim).astype("float32")
    # Run a forward pass to obtain probabilities
    y = model(x, training=False).numpy()
    # Assert output shape is [B, num_classes]
    assert y.shape == (8, num_classes)
    # Assert probabilities sum close to 1 per row (softmax)
    assert np.allclose(y.sum(axis=1), 1.0, atol=1e-5)
