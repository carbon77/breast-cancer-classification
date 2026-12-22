import numpy as np
from PIL import Image

from busi_worker.inference import preprocess_image


def test_preprocessing_converts_grayscale_resizes_and_normalizes():
    mean = np.array([0.25, 0.5, 0.75], dtype=np.float32)[:, None, None]
    std = np.array([0.5, 0.25, 0.125], dtype=np.float32)[:, None, None]
    with Image.new("L", (2, 3), 128) as image:
        tensor = preprocess_image(image, width=6, height=4, mean=mean, std=std)

    assert tensor.shape == (1, 3, 4, 6)
    assert tensor.dtype == np.float32
    expected = np.broadcast_to((128 / 255.0 - mean) / std, (1, 3, 4, 6))
    np.testing.assert_allclose(tensor, expected)
