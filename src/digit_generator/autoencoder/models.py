"""Autoencoder architectures whose latent dimensions correspond to the ten digits."""

import torch
from torch import nn

IMAGE_SIZE = 28
LATENT_DIM = 10


class Autoencoder(nn.Module):
    """Base class: ``encoder`` maps images to latents, ``decoder`` maps latents to images."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the reconstructed images and their latent vectors."""
        latents = self.encoder(images)
        return self.decoder(latents), latents


class DenseAutoencoder(Autoencoder):
    """Autoencoder built from fully connected layers."""

    def __init__(self) -> None:
        encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(IMAGE_SIZE * IMAGE_SIZE, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 16),
            nn.LeakyReLU(),
            nn.Linear(16, LATENT_DIM),
            nn.LeakyReLU(),
        )
        decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 16),
            nn.LeakyReLU(),
            nn.Linear(16, 64),
            nn.LeakyReLU(),
            nn.Linear(64, IMAGE_SIZE * IMAGE_SIZE),
            nn.Sigmoid(),
            nn.Unflatten(1, (1, IMAGE_SIZE, IMAGE_SIZE)),
        )
        super().__init__(encoder, decoder)


class ConvAutoencoder(Autoencoder):
    """Autoencoder built from convolutional and transposed convolutional layers."""

    def __init__(self) -> None:
        encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2d(2),  # 8 x 14 x 14
            nn.Conv2d(8, 4, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool3d((4, 2, 2)),  # 1 x 7 x 7, also pools over the channels
            nn.Flatten(),
            nn.Linear(7 * 7, 32),
            nn.LeakyReLU(),
            nn.Linear(32, LATENT_DIM),
            nn.Sigmoid(),
        )
        decoder = nn.Sequential(
            nn.Unflatten(1, (1, 2, 5)),
            nn.ConvTranspose2d(1, 2, kernel_size=2, stride=(2, 3), padding=1),  # 2 x 2 x 12
            nn.LeakyReLU(),
            nn.ConvTranspose2d(2, 4, kernel_size=2, stride=(2, 3), padding=1),  # 4 x 2 x 33
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(4 * 2 * 33, 512),
            nn.LeakyReLU(),
            nn.Linear(512, IMAGE_SIZE * IMAGE_SIZE),
            nn.Sigmoid(),
            nn.Unflatten(1, (1, IMAGE_SIZE, IMAGE_SIZE)),
        )
        super().__init__(encoder, decoder)
