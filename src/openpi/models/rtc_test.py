"""Training-time real-time chunking (models/rtc.py) in pi0 and pi0.5, at the dummy Gemma sizes."""

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import pi0_config
from openpi.models import rtc
from openpi.shared import nnx_utils

MAX_DELAY = 4


def _config(*, pi05: bool, **kwargs) -> pi0_config.Pi0Config:
    return pi0_config.Pi0Config(
        pi05=pi05, paligemma_variant="dummy", action_expert_variant="dummy", action_horizon=10, **kwargs
    )


def _shake(model) -> None:
    """adaRMS starts at zero (the time has no say) and the dummy sizes start small: give every
    zero-initialized parameter a value, so a time or a prefix can change the output."""
    state = nnx.state(model, nnx.Param)
    rng = np.random.default_rng(0)

    def shake(x):
        return jnp.asarray(rng.normal(0, 0.2, x.shape), x.dtype) if not np.any(np.asarray(x)) else x

    nnx.update(model, jax.tree.map(shake, state))


def test_delay_draw_and_loss_mask():
    logits = rtc.delay_logits(4, "exponential", 1.0)
    # the reference's weights: exp(arange(5)[::-1]), normalized
    ref = np.exp(np.arange(5)[::-1])
    np.testing.assert_allclose(jax.nn.softmax(logits), ref / ref.sum(), rtol=1e-5)
    np.testing.assert_allclose(jax.nn.softmax(rtc.delay_logits(4, "uniform", 1.0)), 0.2, rtol=1e-6)
    delay = rtc.sample_delay(jax.random.key(0), (20000,), 4, "exponential", 1.0)
    assert int(delay.min()) == 0
    assert int(delay.max()) == 4
    np.testing.assert_allclose(np.bincount(np.asarray(delay), minlength=5) / 20000, ref / ref.sum(), atol=0.02)
    with pytest.raises(ValueError, match="distribution"):
        rtc.delay_logits(4, "gauss", 1.0)

    prefix = rtc.prefix_mask(jnp.array([0, 2]), 5)
    assert prefix.tolist() == [[False] * 5, [True, True, False, False, False]]
    loss = jnp.arange(10.0).reshape(2, 5)
    masked = rtc.postfix_loss(loss, prefix)
    assert np.all(np.asarray(masked)[np.asarray(prefix)] == 0)
    # the trainer's mean is the mean over the actions to predict
    np.testing.assert_allclose(jnp.mean(masked), np.asarray(loss)[~np.asarray(prefix)].mean(), rtol=1e-6)


def test_config_refuses_bad_rtc():
    with pytest.raises(ValueError, match="rtc_max_delay"):
        _config(pi05=True, rtc_max_delay=10)
    with pytest.raises(ValueError, match="rtc_delay_distribution"):
        _config(pi05=True, rtc_max_delay=2, rtc_delay_distribution="gauss")
    with pytest.raises(ValueError, match="rtc_delay_temperature"):
        _config(pi05=True, rtc_max_delay=2, rtc_delay_temperature=0.0)


@pytest.mark.parametrize("pi05", [True, False])
def test_a_time_per_action_matches_one_time(pi05):
    """Equal times per action give the one-time embedding: nothing changes for a model without a
    prefix, and a checkpoint trained without rtc loads as it is (the same parameters)."""
    key = jax.random.key(0)
    plain = _config(pi05=pi05).create(key)
    with_rtc = _config(pi05=pi05, rtc_max_delay=MAX_DELAY).create(key)
    assert jax.tree.structure(nnx.state(plain, nnx.Param)) == jax.tree.structure(nnx.state(with_rtc, nnx.Param))

    model = with_rtc
    _shake(model)
    obs = _config(pi05=pi05).fake_obs(2)
    actions = jax.random.normal(key, (2, model.action_horizon, model.action_dim))
    time = jnp.array([0.3, 0.8])
    per_action = jnp.broadcast_to(time[:, None], (2, model.action_horizon))
    tokens, _, _, cond = model.embed_suffix(obs, actions, time)
    tokens_pa, _, _, cond_pa = model.embed_suffix(obs, actions, per_action)
    np.testing.assert_allclose(tokens, tokens_pa, atol=1e-5)
    if pi05:
        assert cond.shape == (2, tokens.shape[-1])
        assert cond_pa.shape == (2, model.action_horizon, tokens.shape[-1])
        np.testing.assert_allclose(jnp.broadcast_to(cond[:, None], cond_pa.shape), cond_pa, atol=1e-5)
    else:
        assert cond is None
        assert cond_pa is None


@pytest.mark.parametrize("pi05", [True, False])
def test_loss_and_prefix_sampling(pi05):
    key = jax.random.key(0)
    config = _config(pi05=pi05, rtc_max_delay=MAX_DELAY, rtc_delay_distribution="uniform")
    model = config.create(key)
    _shake(model)
    obs, act = config.fake_obs(2), config.fake_act(2)
    act = jax.random.normal(key, act.shape)

    # the loss: zero on the given actions of some sample, and a mean over the rest
    losses = [nnx_utils.module_jit(model.compute_loss)(jax.random.key(i), obs, act) for i in range(6)]
    assert all(loss.shape == (2, config.action_horizon) for loss in losses)
    assert all(bool(jnp.all(jnp.isfinite(loss))) for loss in losses)
    assert any(bool(jnp.any(loss[:, 0] == 0)) for loss in losses), "no sample had a prefix in 6 draws"
    assert all(bool(jnp.all(loss[:, MAX_DELAY:] > 0)) for loss in losses), "an action past max_delay was masked"

    sample = nnx_utils.module_jit(model.sample_actions)
    noise = jax.random.normal(jax.random.key(1), (2, config.action_horizon, config.action_dim))
    free = sample(key, obs, num_steps=3, noise=noise)
    prefix = jnp.zeros_like(act).at[:, :3].set(act[:, :3])
    # delay 0: the chunk without a prefix
    none = sample(key, obs, num_steps=3, noise=noise, action_prefix=prefix, delay=jnp.asarray(0))
    np.testing.assert_allclose(none, free, atol=1e-4)
    # delay 3: the chunk starts with the prefix, and the rest is another chunk
    cont = sample(key, obs, num_steps=3, noise=noise, action_prefix=prefix, delay=jnp.asarray(3))
    assert cont.shape == free.shape
    np.testing.assert_array_equal(cont[:, :3], act[:, :3])
    assert not np.allclose(cont[:, 3:], free[:, 3:], atol=1e-4), "the prefix changed nothing"
    # what is past the delay in action_prefix is not read
    junk = prefix.at[:, 3:].set(123.0)
    np.testing.assert_allclose(
        sample(key, obs, num_steps=3, noise=noise, action_prefix=junk, delay=jnp.asarray(3)), cont, atol=1e-5
    )
    with pytest.raises(ValueError, match="rtc_max_delay"):
        model.sample_actions(key, obs, num_steps=3, action_prefix=prefix, delay=MAX_DELAY + 1)

    plain = _config(pi05=pi05).create(key)
    with pytest.raises(ValueError, match="not trained with rtc_max_delay"):
        plain.sample_actions(key, obs, num_steps=3, action_prefix=prefix, delay=2)
