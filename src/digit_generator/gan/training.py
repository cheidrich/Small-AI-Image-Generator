"""Adversarial training of generator and discriminator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf
from tensorflow import keras

from digit_generator.gan.config import GANConfig
from digit_generator.gan.generation import generate_images
from digit_generator.gan.models import NOISE_DIM


@dataclass
class TrainingHistory:
    """Values recorded at the logging and snapshot intervals."""

    steps: list[int] = field(default_factory=list)
    discriminator_losses: list[float] = field(default_factory=list)
    generator_losses: list[float] = field(default_factory=list)
    snapshots: dict[int, np.ndarray] = field(default_factory=dict)


class GANTrainer:
    """Alternates between discriminator and generator updates."""

    def __init__(
        self, generator: keras.Model, discriminator: keras.Model, config: GANConfig
    ) -> None:
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
        self._loss = keras.losses.BinaryCrossentropy()
        self._generator_optimizer = keras.optimizers.Adam(config.learning_rate)
        self._discriminator_optimizer = keras.optimizers.Adam(config.learning_rate)

    def train(self, real_images: np.ndarray) -> TrainingHistory:
        """Train both networks in place on ``real_images``."""
        history = TrainingHistory()
        for step in range(self.config.steps):
            indices = np.random.randint(0, len(real_images), self.config.batch_size)
            discriminator_loss, generator_loss = self._train_step(
                tf.convert_to_tensor(real_images[indices])
            )
            if step % self.config.log_interval == 0:
                self._log(history, step, float(discriminator_loss), float(generator_loss))
            if step % self.config.snapshot_interval == 0:
                history.snapshots[step] = generate_images(self.generator)
        return history

    @tf.function
    def _train_step(self, real_images: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        fake_images = self.generator(self._sample_noise(), training=True)
        real_loss = self._update_discriminator(real_images, is_real=True)
        fake_loss = self._update_discriminator(fake_images, is_real=False)
        generator_loss = self._update_generator()
        return 0.5 * (real_loss + fake_loss), generator_loss

    def _update_discriminator(self, images: tf.Tensor, is_real: bool) -> tf.Tensor:
        with tf.GradientTape() as tape:
            predictions = self.discriminator(images, training=True)
            targets = tf.ones_like(predictions) if is_real else tf.zeros_like(predictions)
            loss = self._loss(targets, predictions)
        variables = self.discriminator.trainable_variables
        gradients = tape.gradient(loss, variables)
        self._discriminator_optimizer.apply_gradients(zip(gradients, variables))
        return loss

    def _update_generator(self) -> tf.Tensor:
        """Reward the generator for images that the discriminator considers real."""
        with tf.GradientTape() as tape:
            fake_images = self.generator(self._sample_noise(), training=True)
            predictions = self.discriminator(fake_images, training=False)
            loss = self._loss(tf.ones_like(predictions), predictions)
        variables = self.generator.trainable_variables
        gradients = tape.gradient(loss, variables)
        self._generator_optimizer.apply_gradients(zip(gradients, variables))
        return loss

    def _sample_noise(self) -> tf.Tensor:
        return tf.random.normal((self.config.batch_size, NOISE_DIM))

    @staticmethod
    def _log(
        history: TrainingHistory, step: int, discriminator_loss: float, generator_loss: float
    ) -> None:
        history.steps.append(step)
        history.discriminator_losses.append(discriminator_loss)
        history.generator_losses.append(generator_loss)
        print(f"Step {step}, D Loss: {discriminator_loss:.4f}, G Loss: {generator_loss:.4f}")
