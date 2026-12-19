import numpy as np

from digit_generator.gan import (
    GANConfig,
    GANTrainer,
    build_discriminator,
    build_generator,
    generate_images,
)


def test_generated_images_have_expected_shape_and_range():
    images = generate_images(build_generator(), count=3)

    assert images.shape == (3, 28, 28)
    assert images.min() >= 0 and images.max() <= 1


def test_training_updates_both_networks_and_records_history():
    generator, discriminator = build_generator(), build_discriminator()
    weights_before = [model.get_weights()[0].copy() for model in (generator, discriminator)]
    config = GANConfig(steps=4, batch_size=8, log_interval=2, snapshot_interval=2)

    history = GANTrainer(generator, discriminator, config).train(
        np.random.rand(16, 28, 28).astype("float32")
    )

    for model, before in zip((generator, discriminator), weights_before):
        assert not np.allclose(model.get_weights()[0], before)
    assert history.steps == [0, 2]
    assert list(history.snapshots) == [0, 2]
