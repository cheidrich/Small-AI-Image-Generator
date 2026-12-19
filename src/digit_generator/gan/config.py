"""Training settings for the GAN."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GANConfig:
    """Hyperparameters of :class:`GANTrainer`. One step processes one batch."""

    steps: int = 10_000
    batch_size: int = 64
    learning_rate: float = 2e-4
    log_interval: int = 100
    snapshot_interval: int = 1_000
