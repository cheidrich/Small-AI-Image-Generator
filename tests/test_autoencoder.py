import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from digit_generator.autoencoder import (
    AutoencoderConfig,
    ConvAutoencoder,
    DenseAutoencoder,
    decode_latents,
    digit_latents,
    load_weights,
    mixed_latent,
    save_weights,
    train_autoencoder,
)

MODEL_CLASSES = [DenseAutoencoder, ConvAutoencoder]


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_forward_shapes(model_class):
    reconstructions, latents = model_class()(torch.rand(4, 1, 28, 28))

    assert reconstructions.shape == (4, 1, 28, 28)
    assert latents.shape == (4, 10)


@pytest.mark.parametrize("model_class", MODEL_CLASSES)
def test_training_reduces_loss(model_class):
    torch.manual_seed(0)
    dataset = TensorDataset(torch.rand(32, 1, 28, 28), torch.arange(32) % 10)

    losses = train_autoencoder(
        model_class(), DataLoader(dataset, batch_size=8), AutoencoderConfig(epochs=5)
    )

    assert len(losses) == 5
    assert losses[-1] < losses[0]


def test_digit_latents():
    latents = digit_latents(active=2.0, inactive=-0.25)

    assert latents.shape == (10, 10)
    assert latents[3, 3] == 2.0
    assert latents[3, 4] == -0.25


def test_mixed_latent():
    latent = mixed_latent({3: 1.0, 9: 10.0}, inactive=-0.25)

    assert latent.tolist() == [[-0.25, -0.25, -0.25, 1, -0.25, -0.25, -0.25, -0.25, -0.25, 10]]


def test_weights_round_trip(tmp_path):
    original, restored = ConvAutoencoder(), ConvAutoencoder()
    path = tmp_path / "nested" / "weights.pth"

    save_weights(original, path)
    load_weights(restored, path)

    latents = digit_latents()
    assert (decode_latents(original, latents) == decode_latents(restored, latents)).all()
