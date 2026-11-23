"""mme (mini_manipulation_env): an xArm 7 in joint space and a DITTO 7-DoF hand.

One input format for training and inference, so the two cannot drift apart: the LeRobot frames
written by ``scripts/mme/convert_mme_to_lerobot.py`` and the observations built by mme's
``openpi`` policy-server adapter both carry

- ``state`` (14,): the arm's 7 measured joints, then the hand's 7 (radians);
- an image under each configured openpi slot name (``base_0_rgb``, ``left_wrist_0_rgb``,
  ``right_wrist_0_rgb``): uint8 (H, W, 3) from the adapter, float (3, H, W) from LeRobot;
- ``prompt``;
- ``actions`` (H, 14), training only: the commanded joints, absolute.

The arm's actions are learned relative to the current state and the hand's absolute
(``DELTA_ACTION_MASK``, applied by the train config with openpi's ``DeltaActions`` /
``AbsoluteActions``), as openpi's ALOHA configs do for joint-space arms.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ACTION_DIM = 14  # arm joints (7), hand joints (7)
DELTA_ACTION_MASK = transforms.make_bool_mask(7, -7)  # the arm relative, the hand absolute


def make_mme_example() -> dict:
    """A random inference input, as mme's adapter builds it (a palm camera only)."""
    return {
        "state": np.random.rand(ACTION_DIM),
        "right_wrist_0_rgb": np.random.randint(256, size=(480, 640, 3), dtype=np.uint8),
        "prompt": "do something",
    }


def _parse_image(image) -> np.ndarray:
    """uint8 (H, W, 3): LeRobot hands images over as float (3, H, W)."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class MmeInputs(transforms.DataTransformFn):
    """mme frames and observations -> openpi's model inputs. A slot without an image is zeros,
    masked out (pi0 and pi0.5; pi0-FAST takes every slot)."""

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        present = {slot: _parse_image(data[slot]) for slot in SLOTS if slot in data}
        if not present:
            raise ValueError(f"no image in any of {SLOTS}; got keys {sorted(data)}")
        blank = np.zeros_like(next(iter(present.values())))
        masked = np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_
        inputs = {
            "state": np.asarray(data["state"]),
            "image": {slot: present.get(slot, blank) for slot in SLOTS},
            "image_mask": {slot: np.True_ if slot in present else masked for slot in SLOTS},
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class MmeOutputs(transforms.DataTransformFn):
    """The model's padded actions -> mme's 14: arm joints, then hand joints."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][..., :ACTION_DIM])}
