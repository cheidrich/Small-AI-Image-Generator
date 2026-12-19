"""Generator and discriminator architectures."""

from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SHAPE = (28, 28)
NOISE_DIM = 100


def build_generator() -> keras.Model:
    """Build the network that maps noise vectors to images."""
    return keras.Sequential(
        [
            keras.Input(shape=(NOISE_DIM,)),
            layers.Dense(128, activation="relu"),
            layers.Dense(IMAGE_SHAPE[0] * IMAGE_SHAPE[1], activation="sigmoid"),
            layers.Reshape(IMAGE_SHAPE),
        ],
        name="generator",
    )


def build_discriminator() -> keras.Model:
    """Build the network that estimates the probability of an image being real."""
    return keras.Sequential(
        [
            keras.Input(shape=IMAGE_SHAPE),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ],
        name="discriminator",
    )
