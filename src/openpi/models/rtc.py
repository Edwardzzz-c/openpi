"""Training-time real-time chunking (RTC): a flow policy that continues an action prefix.

From Black, Ren, Equi and Levine, "Training-Time Action Conditioning for Efficient Real-Time
Chunking" (arXiv 2512.05964), whose Algorithm 1 this follows; the delay weights are the ones of
their simulated experiments (github.com/Physical-Intelligence/real-time-chunking-kinetix,
src/model.py, `simulated_delay`), with a temperature.

While a robot computes its next chunk it keeps executing the current one, so the first d actions
of the new chunk (d: the inference delay in control steps) are already decided. A model trained
with `Pi0Config.rtc_max_delay` is given them: for each training sample a delay d is drawn, the
chunk's first d actions go into the model clean, at the flow time of data, the rest are noised as
usual, and the loss is taken on the rest. The model takes one flow time per action token, which is
how it knows which are given. `Pi0.sample_actions(..., action_prefix, delay)` does the same with
the actions the robot is committed to, so the new chunk continues the old one.

Times are openpi's: data at t=0, noise at t=1 (the paper has them the other way around).
"""

import jax
import jax.numpy as jnp

from openpi.shared import array_typing as at


def delay_logits(max_delay: int, distribution: str, temperature: float) -> jax.Array:
    """Unnormalized log P(d) for d = 0..max_delay."""
    d = jnp.arange(max_delay + 1, dtype=jnp.float32)
    if distribution == "exponential":
        return -d / temperature
    if distribution == "uniform":
        return jnp.zeros_like(d)
    raise ValueError(f"unknown delay distribution {distribution!r}")


def sample_delay(
    rng: at.KeyArrayLike, shape: tuple[int, ...], max_delay: int, distribution: str, temperature: float
) -> jax.Array:
    """Delays in 0..max_delay, both included, of the given batch shape."""
    return jax.random.categorical(rng, delay_logits(max_delay, distribution, temperature), shape=shape)


def prefix_mask(delay: jax.Array, action_horizon: int) -> jax.Array:
    """Delays [*b] -> [*b, ah] bool: true on each chunk's first `delay` actions."""
    return jnp.arange(action_horizon) < jnp.asarray(delay)[..., None]


def postfix_loss(loss: jax.Array, prefix: jax.Array) -> jax.Array:
    """A per-action loss [*b, ah] -> the same shape, zero on the given actions and scaled so that
    its mean (what the trainer takes) is the mean over the actions to predict."""
    keep = jnp.logical_not(prefix).astype(loss.dtype)
    return loss * keep / jnp.mean(keep)
