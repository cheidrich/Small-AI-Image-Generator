"""Training and persistence of the autoencoders."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from digit_generator.autoencoder.config import AutoencoderConfig
from digit_generator.autoencoder.models import LATENT_DIM, Autoencoder


def conditioned_loss(
    reconstructions: torch.Tensor,
    latents: torch.Tensor,
    images: torch.Tensor,
    labels: torch.Tensor,
    config: AutoencoderConfig,
) -> torch.Tensor:
    """Combine the reconstruction error with the distance of latents to one-hot labels."""
    label_targets = F.one_hot(labels, num_classes=LATENT_DIM).float()
    reconstruction_loss = F.mse_loss(reconstructions, images)
    label_loss = F.mse_loss(latents, label_targets)
    return config.reconstruction_weight * reconstruction_loss + config.label_weight * label_loss


def train_autoencoder(
    model: Autoencoder,
    loader: DataLoader,
    config: AutoencoderConfig,
) -> list[float]:
    """Train ``model`` in place and return the mean loss of every epoch."""
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    epoch_losses = []

    model.train()
    for epoch in range(1, config.epochs + 1):
        batch_losses = []
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            reconstructions, latents = model(images)
            loss = conditioned_loss(reconstructions, latents, images, labels, config)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())

        epoch_losses.append(sum(batch_losses) / len(batch_losses))
        print(f"Epoch [{epoch}/{config.epochs}], Loss: {epoch_losses[-1]:.4f}")

    return epoch_losses


def save_weights(model: Autoencoder, path: str | Path) -> None:
    """Save the model weights, creating parent directories if necessary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_weights(model: Autoencoder, path: str | Path) -> None:
    """Load weights written by :func:`save_weights` into ``model``."""
    device = next(model.parameters()).device
    model.load_state_dict(torch.load(path, map_location=device))
