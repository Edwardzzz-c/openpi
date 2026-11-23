"""mme demos -> a LeRobot dataset for openpi (mini_manipulation_env, docs/SPEC-openpi.md).

mme (mini_manipulation_env) records one ``demo_<n>/`` per demonstration: ``data.zarr`` (zarr v2,
one row per 20 Hz tick), ``videos/<camera>.mp4`` and ``config.yaml``. This writes the LeRobot
v2.1 dataset openpi trains on, with one frame per row:

- ``state`` (14,): the arm's measured joints, then the hand's (``arm_joints_obs``,
  ``follower_joint_states``);
- ``actions`` (14,): the joints each was commanded (``arm_joints_action``, ``hand_action``),
  absolute. ``MmeInputs`` makes the arm's relative at training time (``DeltaActions``);
- one 224x224 image per configured openpi slot, the camera's frame resized with padding exactly
  as openpi resizes at inference (``image_tools.resize_with_pad``);
- ``task``: the data config's prompt (openpi turns it into the prompt).

Which demos, and their labels, come from ditto_training's demo reader and checks
(``ditto_pipeline/demos.py``, ``demo_checks.py``; numpy, zarr and yaml only), so pi0.5 trains on
what a ditto_training joint policy would: success-labelled demos, the checks passed, the arm in
joint space (a demo whose ``arm_available`` lacks the joint keys is refused, mme ADR-0019).
Nothing missing is filled in.

    uv run scripts/mme/convert_mme_to_lerobot.py --config <data config>.yaml
        [--skip-bad-demos] [--overwrite] [--ditto-training <checkout>] [--root <dir>]

The data config (YAML):

    repo_id: mme/white_cap_remove_gello   # the dataset's name under $HF_LEROBOT_HOME; never pushed
    prompt: "remove the white cap"        # required
    demos: [/data/white_cap_remove]       # demo dirs, or folders of them
    cameras: {base_0_rgb: front_rgb, right_wrist_0_rgb: palm_rgb}  # openpi slot -> mme camera
    limbs: {arm: right_arm, hand: right_hand}                       # (the default)
    rate_hz: 20                                                     # (the default)

The dataset also gets ``meta/mme.json``: the data config, each source demo with the git SHAs it
was recorded at, and what the checks left out.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
import sys

import numpy as np
import yaml

SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")  # pi0.5's image inputs
IMAGE_SIZE = 224  # pi0.5's input resolution; the dataset stores images already at it
DITTO_TRAINING = pathlib.Path(__file__).resolve().parents[3] / "ditto_training"  # beside the fork


class ExportError(Exception):
    """A data config or demo set that cannot be exported; the message says why."""


@dataclasses.dataclass(frozen=True)
class DataConfig:
    repo_id: str
    prompt: str
    demos: list[str]
    cameras: dict[str, str]  # openpi image slot -> mme camera
    limbs: dict[str, str] = dataclasses.field(default_factory=lambda: {"arm": "right_arm", "hand": "right_hand"})
    rate_hz: float = 20.0

    @classmethod
    def load(cls, path: str | pathlib.Path) -> DataConfig:
        raw = yaml.safe_load(pathlib.Path(path).read_text()) or {}
        fields = {f.name for f in dataclasses.fields(cls)}
        if unknown := sorted(set(raw) - fields):
            raise ExportError(f"{path}: unknown keys {unknown} (known: {sorted(fields)})")
        try:
            config = cls(**raw)
        except TypeError as e:
            raise ExportError(f"{path}: {e}") from None
        config.validate()
        return config

    def validate(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ExportError("the data config needs a prompt: pi0.5 is conditioned on it")
        if not self.repo_id or not self.demos:
            raise ExportError("the data config needs a repo_id and at least one demos entry")
        if not self.cameras:
            raise ExportError(f"the data config maps no camera to an image slot {SLOTS}")
        if bad := sorted(set(self.cameras) - set(SLOTS)):
            raise ExportError(f"unknown image slots {bad}; pi0.5's are {SLOTS}")
        if sorted(self.limbs) != ["arm", "hand"]:
            raise ExportError(f"limbs must name one arm and one hand, got {self.limbs}")


def use_ditto_training(path: str | pathlib.Path | None = None) -> None:
    """Make ditto_training's ``ditto_pipeline`` importable (its demo reader and checks)."""
    root = pathlib.Path(path or DITTO_TRAINING).expanduser().resolve()
    if not (root / "ditto_pipeline" / "demo_checks.py").exists():
        raise ExportError(f"no ditto_training checkout at {root} (pass --ditto-training)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def select(config: DataConfig, *, skip_bad: bool = False):
    """(layout, demos to export, every report) after ditto_training's checks, or ExportError.

    As ditto_training's ``select_demos``: a demo that fails a check stops the export unless
    ``skip_bad``; a failure- or unlabelled demo is left out (its ADR-0006)."""
    from ditto_pipeline.demo_checks import check_demos
    from ditto_pipeline.demo_checks import format_report
    from ditto_pipeline.demo_checks import left_out_summary
    from ditto_pipeline.demos import find_demos
    from ditto_pipeline.demos import layout_for

    try:
        demos = find_demos(config.demos)
        layout = layout_for("mme", demos, cameras=list(config.cameras.values()), arm_action="joints")
    except (FileNotFoundError, ValueError) as e:
        raise ExportError(str(e)) from None
    want = {"robot0": config.limbs["arm"], "fa0": config.limbs["hand"]}
    if layout.limbs != want or len(layout.arms) != 1 or len(layout.hands) != 1:
        raise ExportError(f"the demos' limbs {layout.limbs} are not the data config's {want}")
    reports = check_demos(demos, layout)
    for r in reports:  # the rate is the policy's: one dataset, one rate
        if r.ok and not r.left_out and abs(r.rate_hz - config.rate_hz) > 0.01 * config.rate_hz:
            r.error("rate", f"recorded at {r.rate_hz:.1f} Hz, the data config is {config.rate_hz:g}")
    bad = [r for r in reports if not r.ok]
    left_out = [r for r in reports if r.left_out]
    if bad or left_out or any(r.warnings for r in reports):
        print(format_report(reports))
    if bad and not skip_bad:
        names = ", ".join(r.name for r in bad)
        raise ExportError(
            f"{len(bad)} demo(s) failed the checks ({names}); nothing was exported. "
            "Fix them, or pass --skip-bad-demos to export the others."
        )
    good = [r for r in reports if r.trainable]
    if not good:
        summary = f" ({left_out_summary(reports)})" if left_out else ""
        raise ExportError(f"no valid success-labelled demos{summary}")
    return layout, [r.demo for r in good], reports


def demo_frames(demo: pathlib.Path, layout, config: DataConfig):
    """One demo's frames, row by row, as LeRobot ``add_frame`` takes them."""
    from ditto_pipeline.ditto_camera_loader import load_camera_rgb
    from openpi_client.image_tools import resize_with_pad
    import zarr

    data = zarr.open(str(demo / "data.zarr"), mode="r")
    arm, hand = layout.arms[0], layout.hands[0]
    state = np.concatenate([data[arm.obs_key][:], data[hand.state_key][:]], axis=1)
    actions = np.concatenate([data[arm.action_key][:], data[hand.action_key][:]], axis=1)
    images = {}
    for slot, camera in config.cameras.items():
        width, height = _video_size(demo / "videos" / f"{camera}.mp4")
        # at its own size ditto's loader only decodes and row-syncs (no crop, no resize)
        frames = load_camera_rgb(demo, data, camera, out_res=(width, height))
        images[slot] = resize_with_pad(frames, IMAGE_SIZE, IMAGE_SIZE)
    for i in range(len(state)):
        yield {
            "state": state[i].astype(np.float32),
            "actions": actions[i].astype(np.float32),
            **{slot: frames[i] for slot, frames in images.items()},
            "task": config.prompt,
        }


def _video_size(path: pathlib.Path) -> tuple[int, int]:
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return stream.codec_context.width, stream.codec_context.height


def features(config: DataConfig) -> dict:
    image = {"dtype": "image", "shape": (IMAGE_SIZE, IMAGE_SIZE, 3), "names": ["height", "width", "channel"]}
    joints = [f"arm_joint{i}" for i in range(1, 8)] + [f"hand_joint{i}" for i in range(1, 8)]
    return {
        **{slot: dict(image) for slot in config.cameras},
        "state": {"dtype": "float32", "shape": (14,), "names": joints},
        "actions": {"dtype": "float32", "shape": (14,), "names": joints},
    }


def provenance(config: DataConfig, demos, reports) -> dict:
    """``meta/mme.json``: where the dataset came from."""
    sources = []
    for demo in demos:
        snapshot = yaml.safe_load((demo / "config.yaml").read_text()) or {}
        sources.append({"demo": str(demo), "git": snapshot.get("git", {})})
    return {
        "data_config": dataclasses.asdict(config),
        "demos": sources,
        "left_out": {str(r.demo): r.left_out for r in reports if r.left_out},
        "skipped": {str(r.demo): r.errors for r in reports if not r.ok},
    }


def export(
    config: DataConfig,
    *,
    root: str | pathlib.Path | None = None,
    skip_bad: bool = False,
    overwrite: bool = False,
) -> pathlib.Path:
    """Write the dataset; returns its directory (``root``, else ``$HF_LEROBOT_HOME/<repo_id>``)."""
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    layout, demos, reports = select(config, skip_bad=skip_bad)
    out = pathlib.Path(root) if root is not None else HF_LEROBOT_HOME / config.repo_id
    if out.exists():
        if not overwrite:
            raise ExportError(f"{out} exists; pass --overwrite to replace it")
        shutil.rmtree(out)
    dataset = LeRobotDataset.create(
        repo_id=config.repo_id,
        root=out,
        fps=round(config.rate_hz),
        robot_type="xarm7_ditto",
        features=features(config),
        use_videos=False,
        image_writer_threads=4,
    )
    for demo in demos:
        for frame in demo_frames(demo, layout, config):
            dataset.add_frame(frame)
        dataset.save_episode()
    (out / "meta" / "mme.json").write_text(json.dumps(provenance(config, demos, reports), indent=2))
    print(f"exported {len(demos)} demo(s) to {out}")
    return out


def main(
    config: str,
    *,
    skip_bad_demos: bool = False,
    overwrite: bool = False,
    ditto_training: str | None = None,
    root: str | None = None,
) -> None:
    """Export mme demos to a LeRobot dataset (see the module docstring for the data config).

    Args:
        config: the data config (YAML).
        skip_bad_demos: export the demos that pass the checks, leaving out the ones that fail.
        overwrite: replace an existing dataset.
        ditto_training: a ditto_training checkout (default: beside this fork, in mme).
        root: where to write the dataset (default: $HF_LEROBOT_HOME/<repo_id>).
    """
    try:
        use_ditto_training(ditto_training)
        export(DataConfig.load(config), root=root, skip_bad=skip_bad_demos, overwrite=overwrite)
    except ExportError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    import tyro

    tyro.cli(main)
