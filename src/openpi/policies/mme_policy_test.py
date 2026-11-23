import numpy as np
import pytest

from openpi import transforms
from openpi.models import model as _model
from openpi.policies import mme_policy


def test_a_lerobot_frame_becomes_model_inputs_with_unused_slots_masked():
    frame = {
        "state": np.arange(14, dtype=np.float32),
        "actions": np.ones((4, 14), dtype=np.float32),
        "right_wrist_0_rgb": np.full((3, 224, 224), 0.5, dtype=np.float32),  # as LeRobot loads it
        "prompt": "remove the white cap",
        "timestamp": 0.0,  # LeRobot's own keys are dropped
    }
    out = mme_policy.MmeInputs(_model.ModelType.PI05)(frame)
    assert set(out) == {"state", "image", "image_mask", "actions", "prompt"}
    assert out["image"]["right_wrist_0_rgb"].shape == (224, 224, 3)
    assert out["image"]["right_wrist_0_rgb"].dtype == np.uint8
    assert out["image"]["right_wrist_0_rgb"][0, 0, 0] == 127
    assert out["image_mask"] == {"base_0_rgb": False, "left_wrist_0_rgb": False, "right_wrist_0_rgb": True}
    assert not out["image"]["base_0_rgb"].any()
    np.testing.assert_array_equal(out["state"], frame["state"])
    assert out["prompt"] == frame["prompt"]


def test_an_adapter_observation_has_no_actions_and_keeps_its_camera_size():
    out = mme_policy.MmeInputs(_model.ModelType.PI05)(mme_policy.make_mme_example())
    assert "actions" not in out
    assert out["image"]["right_wrist_0_rgb"].shape == (480, 640, 3)  # the model's ResizeImages pads it
    assert out["image"]["left_wrist_0_rgb"].shape == (480, 640, 3)


def test_pi0_fast_takes_every_slot():
    out = mme_policy.MmeInputs(_model.ModelType.PI0_FAST)(mme_policy.make_mme_example())
    assert all(out["image_mask"].values())


def test_an_observation_without_any_image_is_refused():
    with pytest.raises(ValueError, match="no image"):
        mme_policy.MmeInputs(_model.ModelType.PI05)({"state": np.zeros(14), "prompt": "x"})


def test_the_arm_is_learned_relative_and_the_hand_absolute_and_both_round_trip():
    rng = np.random.default_rng(0)
    state = rng.normal(size=14)
    actions = rng.normal(size=(50, 14))
    mask = mme_policy.DELTA_ACTION_MASK
    delta = transforms.DeltaActions(mask)({"state": state, "actions": actions.copy()})["actions"]
    np.testing.assert_allclose(delta[:, :7], actions[:, :7] - state[:7])
    np.testing.assert_array_equal(delta[:, 7:], actions[:, 7:])
    back = transforms.AbsoluteActions(mask)({"state": state, "actions": delta})["actions"]
    np.testing.assert_allclose(back, actions, atol=1e-12)


def test_outputs_are_the_first_14_of_the_padded_actions():
    padded = np.arange(50 * 32, dtype=np.float32).reshape(50, 32)
    out = mme_policy.MmeOutputs()({"actions": padded, "state": np.zeros(32)})
    assert set(out) == {"actions"}
    np.testing.assert_array_equal(out["actions"], padded[:, :14])
