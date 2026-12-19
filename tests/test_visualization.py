import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from digit_generator.visualization import plot_images


def test_grid_fits_all_images():
    figure = plot_images(np.zeros((7, 28, 28)), columns=5)

    assert len(figure.axes) == 10


def test_rejects_mismatched_titles():
    with pytest.raises(ValueError, match="titles"):
        plot_images(np.zeros((2, 28, 28)), titles=["only one"])
