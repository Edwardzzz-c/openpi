"""A synthetic mme demo in mme's on-disk schema (zarr v2 rows, an mp4 per camera, config.yaml),
for the exporter's tests and mme's openpi adapter tests. No package imports: mme loads it by path."""

import pathlib

import av
import numpy as np
import yaml
import zarr

ROWS, W, H = 12, 64, 48  # a 4:3 camera: resized with padding to 224 x 168, 28 rows top and bottom


def write_demo(root: pathlib.Path, i: int, *, success=True, rate_hz=20.0, leader="gello"):
    """An mme GELLO teleop demo (or, with ``leader="trakstar"``, a pose-space one)."""
    demo = root / f"demo_{i}"
    (demo / "videos").mkdir(parents=True)
    joints = leader == "gello"
    t = np.arange(ROWS, dtype=np.float64)
    arm_q = 0.1 * i + 0.01 * t[:, None] + np.arange(7)  # every value distinct
    hand_q = -0.02 * t[:, None] + np.arange(7) / 10
    nan7 = np.full((ROWS, 7), np.nan)
    rows = {
        "timestamp": 1000.0 + t / rate_hz,
        "t_mono": (t / rate_hz * 1e9).astype(np.int64),
        "arm_obs": np.zeros((ROWS, 6)),
        "arm_action": np.full((ROWS, 6), np.nan) if joints else np.zeros((ROWS, 6)),
        "arm_joints_obs": arm_q,
        "arm_joints_action": arm_q + 0.5 if joints else nan7,
        "follower_joint_states": hand_q,
        "hand_action": hand_q + 0.25,
        "leader_joint_states": hand_q,
        "control_mode_right_arm": np.ones(ROWS, dtype=np.int64),
        "control_mode_right_hand": np.ones(ROWS, dtype=np.int64),
        "intervention": np.zeros(ROWS, dtype=bool),
        "intervention_kind": np.zeros(ROWS, dtype=np.int64),
        "palm_rgb_video_frame_idx": np.arange(ROWS, dtype=np.int64),
        "palm_rgb_src_frame_idx": np.arange(ROWS, dtype=np.int64),
    }
    data = zarr.open_group(str(demo / "data.zarr"), mode="w", zarr_format=2)
    for key, value in rows.items():
        data.create_array(key, shape=value.shape, dtype=value.dtype)[...] = value
    data.attrs.update(
        {
            "schema_version": 1,
            "status": "complete",
            "success": success,
            "sample_rate_hz": rate_hz,
            "camera_keys": ["palm_rgb"],
            "camera_storage": "mp4",
            "arm_leader": {"right_arm": leader},
            "arm_command_space": {"right_arm": "joints" if joints else "pose"},
            "arm_available": {
                "right_arm": ["arm_obs", "arm_joints_obs"] + (["arm_joints_action"] if joints else ["arm_action"])
            },
        }
    )
    with av.open(str(demo / "videos" / "palm_rgb.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=round(rate_hz))
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        for k in range(ROWS):  # frame k is a flat grey of level 40 + 10 k
            image = np.full((H, W, 3), 40 + 10 * k, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())
    rig = {
        "limbs": {
            "right_arm": {"kind": "arm", "follower": "xarm", "leader": leader},
            "right_hand": {"kind": "hand", "follower": "ditto", "leader": "ditto"},
        },
        "sensors": {"palm_rgb": "realsense"},
        "services": {"xarm": {"kind": "xarm"}, "ditto": {"kind": "ditto"}, "realsense": {"kind": "realsense"}},
    }
    git = {"mme": "abc123", "third_party/ditto_training": "def456"}
    (demo / "config.yaml").write_text(yaml.safe_dump({"rig": rig, "session": {"mode": "teleop"}, "git": git}))
    return demo
