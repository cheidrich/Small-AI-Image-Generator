"""Training settings for the autoencoders."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AutoencoderConfig:
    """Hyperparameters of :func:`train_autoencoder`."""

    epochs: int = 15
    learning_rate: float = 1e-3
    reconstruction_weight: float = 0.5
    label_weight: float = 20.0
