import jax
import numpy as np
import pytest

from openpi import transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import tokenizer as _tokenizer
from openpi.policies import mme_policy
from openpi.policies import policy as _policy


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


def _mme_policy(*, rtc_max_delay: int) -> _policy.Policy:
    """A pi0.5 at the dummy sizes behind mme's transforms, in the order create_trained_policy puts
    them, with made-up norm stats."""
    config = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        action_horizon=10,
        rtc_max_delay=rtc_max_delay,
    )
    rng = np.random.default_rng(0)

    def stats() -> transforms.NormStats:
        mean = rng.normal(size=mme_policy.ACTION_DIM)
        return transforms.NormStats(mean=mean, std=np.ones_like(mean), q01=mean - 2.0, q99=mean + 3.0)

    norm_stats = {"state": stats(), "actions": stats()}
    mask = mme_policy.DELTA_ACTION_MASK
    return _policy.Policy(
        config.create(jax.random.key(0)),
        transforms=[
            mme_policy.MmeInputs(config.model_type),
            transforms.DeltaActions(mask),
            transforms.Normalize(norm_stats, use_quantiles=True),
            transforms.ResizeImages(224, 224),
            transforms.TokenizePrompt(_tokenizer.PaligemmaTokenizer(config.max_token_len), discrete_state_input=True),
            transforms.PadStatesAndActions(config.action_dim),
        ],
        output_transforms=[
            transforms.Unnormalize(norm_stats, use_quantiles=True),
            transforms.AbsoluteActions(mask),
            mme_policy.MmeOutputs(),
        ],
        sample_kwargs={"num_steps": 2},
    )


def test_a_policy_trained_with_rtc_continues_the_actions_the_robot_is_committed_to():
    policy = _mme_policy(rtc_max_delay=4)
    assert policy.rtc_max_delay == 4
    obs = mme_policy.make_mme_example()
    # absolute joints, as mme executes them: the arm near its state, the hand anywhere
    prefix = obs["state"] + np.random.default_rng(1).normal(scale=0.1, size=(3, mme_policy.ACTION_DIM))

    free = policy.infer(dict(obs))["actions"]
    assert free.shape == (10, mme_policy.ACTION_DIM)
    chunk = policy.infer({**obs, "action_prefix": prefix})["actions"]
    assert chunk.shape == free.shape
    # the chunk starts with the prefix, back in absolute units through the same transforms
    np.testing.assert_allclose(chunk[:3], prefix, atol=1e-4)
    assert np.isfinite(chunk).all()
    # no prefix at all, or an empty one: a whole new chunk
    assert policy.infer({**obs, "action_prefix": prefix[:0]})["actions"].shape == free.shape
    assert policy.infer({**obs, "action_prefix": None})["actions"].shape == free.shape

    with pytest.raises(ValueError, match="rtc_max_delay 4"):
        policy.infer({**obs, "action_prefix": np.zeros((5, mme_policy.ACTION_DIM))})
    with pytest.raises(ValueError, match="steps, action dim"):
        policy.infer({**obs, "action_prefix": np.zeros(mme_policy.ACTION_DIM)})


def test_a_policy_trained_without_rtc_refuses_an_action_prefix():
    policy = _mme_policy(rtc_max_delay=0)
    assert policy.rtc_max_delay == 0
    obs = mme_policy.make_mme_example()
    with pytest.raises(ValueError, match="not trained with rtc_max_delay"):
        policy.infer({**obs, "action_prefix": np.zeros((2, mme_policy.ACTION_DIM))})
    assert policy.infer(obs)["actions"].shape == (10, mme_policy.ACTION_DIM)
