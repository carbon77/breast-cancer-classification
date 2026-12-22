import numpy as np

from busi_worker.heatmap import attention_rollout, grad_cam


def test_grad_cam_uses_the_target_class_gradient_and_drops_negative_scores():
    features = np.array([[[1, 0]], [[0, 2]]], dtype=np.float32)
    np.testing.assert_array_equal(grad_cam(features, np.array([2, -1])), [[1, 0]])
    np.testing.assert_array_equal(grad_cam(features, np.array([-1, 3])), [[0, 3]])


def test_attention_rollout_averages_heads_and_propagates_through_previous_layer():
    identity = np.eye(3, dtype=np.float32)
    patch_link = identity[[0, 2, 2]]
    cls_link = identity[[1, 1, 2]]
    early = np.array([[patch_link, patch_link, patch_link]])
    late = np.array([[cls_link, cls_link, identity]])

    np.testing.assert_allclose(
        attention_rollout([early, late], (1, 2)), [[1 / 6, 1 / 6]]
    )
    np.testing.assert_allclose(attention_rollout([late, early], (1, 2)), [[1 / 3, 0]])
