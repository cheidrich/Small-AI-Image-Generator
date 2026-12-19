"""MNIST loading for the GAN."""

import numpy as np
from tensorflow import keras


def load_mnist_images() -> np.ndarray:
    """Return the MNIST training images as floats in ``[0, 1]``."""
    (images, _), _ = keras.datasets.mnist.load_data()
    return images.astype("float32") / 255.0
