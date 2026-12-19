"""MNIST loading for the autoencoders."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def create_mnist_loader(
    data_dir: str | Path = "data",
    batch_size: int = 64,
    digits: Collection[int] | None = None,
) -> DataLoader:
    """Return a shuffled MNIST training loader, optionally restricted to ``digits``."""
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = datasets.MNIST(root=str(data_dir), train=True, transform=transform, download=True)

    if digits is not None:
        mask = torch.isin(dataset.targets, torch.tensor(sorted(digits)))
        dataset.data = dataset.data[mask]
        dataset.targets = dataset.targets[mask]

    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
