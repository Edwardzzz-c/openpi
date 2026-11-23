"""The mme -> LeRobot exporter, on synthetic demos written in mme's on-disk schema (zarr v2 rows,
an mp4 per camera, config.yaml), checked by mme's ditto_training checkout."""

import json
import pathlib

import numpy as np
import pytest
import yaml
import zarr

from scripts.mme import convert_mme_to_lerobot as convert
from scripts.mme.fake_demo import ROWS
from scripts.mme.fake_demo import write_demo

PROMPT = "remove the white cap"


@pytest.fixture(autouse=True)
def _ditto_training():
    if not (convert.DITTO_TRAINING / "ditto_pipeline").exists():
        pytest.skip("needs mme's ditto_training checkout beside the fork")
    convert.use_ditto_training()


def config_for(root: pathlib.Path, **changes) -> convert.DataConfig:
    fields = {
        "repo_id": "mme/test",
        "prompt": PROMPT,
        "demos": [str(root)],
        "cameras": {"right_wrist_0_rgb": "palm_rgb"},
    }
    return convert.DataConfig(**{**fields, **changes})


def test_every_row_becomes_a_frame_with_joint_state_and_actions_and_the_prompt(tmp_path):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    demos = [write_demo(tmp_path / "data", i) for i in range(2)]
    out = convert.export(config_for(tmp_path / "data"), root=tmp_path / "dataset")
    fps = 20
    # as openpi's data loader opens it: an action chunk per frame
    dataset = LeRobotDataset("mme/test", root=out, delta_timestamps={"actions": [k / fps for k in range(4)]})
    assert dataset.num_episodes == 2
    assert len(dataset) == 2 * ROWS
    for i, demo in enumerate(demos):
        data = zarr.open(str(demo / "data.zarr"), mode="r")
        state = np.concatenate([data["arm_joints_obs"][:], data["follower_joint_states"][:]], axis=1)
        actions = np.concatenate([data["arm_joints_action"][:], data["hand_action"][:]], axis=1)
        for row in (0, ROWS - 1):
            frame = dataset[i * ROWS + row]
            np.testing.assert_allclose(frame["state"].numpy(), state[row], rtol=1e-6)
            np.testing.assert_allclose(frame["actions"][0].numpy(), actions[row], rtol=1e-6)
            assert frame["task"] == PROMPT
            image = frame["right_wrist_0_rgb"].numpy()  # (3, 224, 224) in [0, 1]
            assert image.shape == (3, convert.IMAGE_SIZE, convert.IMAGE_SIZE)
            assert image[:, :24].max() == 0  # the 4:3 padding, top
            assert image[:, -24:].max() == 0  # and bottom
            assert abs(image[:, 40:184].mean() * 255 - (40 + 10 * row)) < 4  # the row's own frame
    meta = json.loads((out / "meta" / "mme.json").read_text())
    assert meta["data_config"]["prompt"] == PROMPT
    assert [d["git"]["mme"] for d in meta["demos"]] == ["abc123", "abc123"]


def test_a_trakstar_demo_has_no_joint_action_and_stops_the_export(tmp_path, capsys):
    write_demo(tmp_path, 0)
    write_demo(tmp_path, 1, leader="trakstar")
    with pytest.raises(convert.ExportError, match="demo_1"):
        convert.export(config_for(tmp_path), root=tmp_path / "out")
    assert "arm_joints_action" in capsys.readouterr().out  # ditto's report says what is missing
    assert not (tmp_path / "out").exists()
    out = convert.export(config_for(tmp_path), root=tmp_path / "out", skip_bad=True)
    assert json.loads((out / "meta" / "mme.json").read_text())["skipped"].keys() == {str(tmp_path / "demo_1")}


def test_failed_and_unlabelled_demos_are_left_out(tmp_path):
    write_demo(tmp_path, 0, success=False)
    write_demo(tmp_path, 1, success=None)
    with pytest.raises(convert.ExportError, match="failure: demo_0; unlabelled: demo_1"):
        convert.export(config_for(tmp_path), root=tmp_path / "out")
    write_demo(tmp_path, 2)
    out = convert.export(config_for(tmp_path), root=tmp_path / "out")
    assert len(json.loads((out / "meta" / "mme.json").read_text())["left_out"]) == 2


def test_a_demo_at_another_rate_is_refused(tmp_path, capsys):
    write_demo(tmp_path, 0, rate_hz=10.0)
    with pytest.raises(convert.ExportError, match="demo_0"):
        convert.export(config_for(tmp_path), root=tmp_path / "out")
    assert "recorded at 10.0 Hz" in capsys.readouterr().out


def test_an_existing_dataset_is_replaced_only_with_overwrite(tmp_path):
    write_demo(tmp_path / "data", 0)
    config = config_for(tmp_path / "data")
    convert.export(config, root=tmp_path / "out")
    with pytest.raises(convert.ExportError, match="--overwrite"):
        convert.export(config, root=tmp_path / "out")
    convert.export(config, root=tmp_path / "out", overwrite=True)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"prompt": ""}, "prompt"),
        ({"prompt": None}, "prompt"),
        ({"cameras": {"wrist": "palm_rgb"}}, "unknown image slots"),
        ({"limbs": {"arm": "right_arm"}}, "one arm and one hand"),
    ],
)
def test_a_bad_data_config_is_refused(tmp_path, changes, match):
    raw = {**{k: v for k, v in vars(config_for(tmp_path)).items() if k not in ("limbs", "rate_hz")}, **changes}
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(convert.ExportError, match=match):
        convert.DataConfig.load(path)


def test_an_unknown_data_config_key_is_refused(tmp_path):
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({**vars(config_for(tmp_path)), "push_to_hub": True}))
    with pytest.raises(convert.ExportError, match="push_to_hub"):
        convert.DataConfig.load(path)
