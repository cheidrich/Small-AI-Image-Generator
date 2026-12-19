"""Sampling images from a trained generator."""

import numpy as np
import tensorflow as tf
from tensorflow import keras

from digit_generator.gan.models import NOISE_DIM


def generate_images(generator: keras.Model, count: int = 16) -> np.ndarray:
    """Generate ``count`` images from random noise."""
    noise = tf.random.normal((count, NOISE_DIM))
    return generator(noise, training=False).numpy()
