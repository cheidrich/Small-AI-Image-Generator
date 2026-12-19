"""Creating latent vectors and decoding them into images."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from digit_generator.autoencoder.models import LATENT_DIM, Autoencoder


def digit_latents(active: float = 1.0, inactive: float = 0.0) -> torch.Tensor:
    """Return one latent vector per digit, with ``active`` at the position of that digit."""
    is_active = torch.eye(LATENT_DIM, dtype=torch.bool)
    return torch.where(is_active, torch.tensor(active), torch.tensor(inactive))


def mixed_latent(digit_weights: Mapping[int, float], inactive: float = 0.0) -> torch.Tensor:
    """Return a single latent vector that blends several digits by weight."""
    latent = torch.full((1, LATENT_DIM), inactive)
    for digit, weight in digit_weights.items():
        latent[0, digit] = weight
    return latent


def random_latents(count: int = 1) -> torch.Tensor:
    """Return ``count`` latent vectors drawn from a standard normal distribution."""
    return torch.randn(count, LATENT_DIM)


@torch.no_grad()
def decode_latents(model: Autoencoder, latents: torch.Tensor) -> np.ndarray:
    """Decode latents into an array of images with shape ``(count, height, width)``."""
    model.eval()
    device = next(model.parameters()).device
    return model.decoder(latents.to(device)).squeeze(1).cpu().numpy()
