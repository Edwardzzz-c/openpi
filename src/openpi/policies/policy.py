from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        # training-time RTC (models/rtc.py): the longest action prefix the model continues
        self._rtc_max_delay = 0 if is_pytorch else int(getattr(model, "rtc_max_delay", 0))

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        """`obs["action_prefix"]` (optional, [d, env action dim], d >= 0): the actions the robot will
        execute while this call runs, in the units and layout of a training frame's `actions`. A
        model trained with `rtc_max_delay` (models/rtc.py) continues them: the chunk returned starts
        with them. They go through the input transforms as a training frame's actions do."""
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        prefix = inputs.pop("action_prefix", None)
        has_prefix = prefix is not None
        if has_prefix:
            self._check_action_prefix(prefix)
            inputs["actions"] = np.asarray(prefix, dtype=np.float32)
        inputs = self._input_transform(inputs)
        prefix = inputs.pop("actions", None) if has_prefix else None
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise
        if self._rtc_max_delay:
            # always passed to a model trained with a prefix, so the sampler is compiled once
            horizon, action_dim = self._model.action_horizon, self._model.action_dim
            padded = np.zeros((1, horizon, action_dim), dtype=np.float32)
            delay = 0 if prefix is None else len(prefix)
            if delay:
                padded[0, :delay] = np.asarray(prefix)[:, :action_dim]
            sample_kwargs["action_prefix"] = jnp.asarray(padded)
            sample_kwargs["delay"] = jnp.asarray(delay, dtype=jnp.int32)

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def rtc_max_delay(self) -> int:
        """The longest `action_prefix` `infer` continues; 0: the model takes none."""
        return self._rtc_max_delay

    def _check_action_prefix(self, prefix) -> None:
        if not self._rtc_max_delay:
            raise ValueError(
                "action_prefix: this policy's model was not trained with rtc_max_delay"
                + (" (training-time RTC is in the JAX models only)" if self._is_pytorch_model else "")
            )
        prefix = np.asarray(prefix)
        if prefix.ndim != 2:
            raise ValueError(f"action_prefix must be [steps, action dim], got shape {prefix.shape}")
        if len(prefix) > self._rtc_max_delay:
            raise ValueError(
                f"action_prefix of {len(prefix)} steps: the model was trained with rtc_max_delay {self._rtc_max_delay}"
            )

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
