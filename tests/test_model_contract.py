import numpy as np
from busi_core import CLASSES
from busi_worker.inference import preprocess_image
from PIL import Image

from tests.fixture_model import FIXTURE_CONFIG, PIXELS, reference_predictor


def test_model_contract_on_cpu():
    predictor = reference_predictor(FIXTURE_CONFIG)
    assert predictor.session.get_providers() == ["CPUExecutionProvider"]
    assert predictor.classes == CLASSES
    (input_meta,) = predictor.session.get_inputs()
    (output_meta,) = predictor.session.get_outputs()
    assert input_meta.name == predictor.input_name == "images"
    assert output_meta.name == predictor.output_name == "logits"
    assert input_meta.type == output_meta.type == "tensor(float)"
    assert input_meta.shape == [1, 3, 4, 6]
    assert output_meta.shape == [1, len(CLASSES)]

    with Image.new("RGB", (8, 8), PIXELS) as image:
        tensor = preprocess_image(
            image,
            width=predictor.width,
            height=predictor.height,
            mean=predictor.mean,
            std=predictor.std,
        )
        (logits,) = predictor.session.run([output_meta.name], {input_meta.name: tensor})

    assert logits.shape == (1, len(CLASSES))
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()
    np.testing.assert_allclose(logits[0], np.asarray(PIXELS) / 255, rtol=1e-6)
