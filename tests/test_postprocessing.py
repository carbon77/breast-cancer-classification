import numpy as np
import pytest
from busi_core import CLASSES
from busi_worker.inference import postprocess_logits


def test_postprocessing_maps_class_and_normalizes_probabilities():
    scores = np.asarray([[1000.0, 1002.0, 1001.0]], dtype=np.float32)
    label, probabilities = postprocess_logits(scores, CLASSES)
    assert label == "benign"
    assert tuple(probabilities) == CLASSES
    assert sum(probabilities.values()) == pytest.approx(1.0)
    expected = np.exp([-2.0, 0.0, -1.0])
    assert list(probabilities.values()) == pytest.approx(expected / expected.sum())


@pytest.mark.parametrize(
    "scores",
    [
        np.zeros(3),
        np.zeros((2, 3)),
        np.zeros((1, 2)),
        np.array([[1.0, np.nan, 2.0]]),
        np.array([[1.0, np.inf, 2.0]]),
    ],
    ids=["missing-batch", "extra-batch", "wrong-class-count", "nan", "infinity"],
)
def test_postprocessing_rejects_invalid_outputs(scores):
    with pytest.raises(ValueError, match="ONNX"):
        postprocess_logits(scores, CLASSES)
