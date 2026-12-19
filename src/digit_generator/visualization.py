"""Plotting helpers shared by all models."""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def plot_images(
    images: Sequence[np.ndarray] | np.ndarray,
    columns: int = 5,
    titles: Sequence[str] | None = None,
    suptitle: str | None = None,
    cell_size: float = 1.5,
) -> Figure:
    """Draw grayscale images of shape ``(height, width)`` in a grid."""
    if len(images) == 0:
        raise ValueError("At least one image is required.")
    if titles is not None and len(titles) != len(images):
        raise ValueError("The number of titles must match the number of images.")

    columns = min(columns, len(images))
    rows = math.ceil(len(images) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * cell_size, rows * cell_size),
        squeeze=False,
        layout="constrained",
    )
    for axis in axes.flat:
        axis.axis("off")
    for index, (axis, image) in enumerate(zip(axes.flat, images)):
        axis.imshow(image, cmap="gray")
        if titles is not None:
            axis.set_title(titles[index])
    if suptitle is not None:
        figure.suptitle(suptitle)
    return figure
