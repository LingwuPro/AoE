"""Shared adapter regressions using only CPU tensors, a PNG and a pose sidecar."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from aoe_guided_cosmos3_droid.alignment import droid_windows
from aoe_guided_cosmos3_droid.canonical import canonicalize_anchor_sequence
from aoe_idm import canonical
from aoe_idm.replay import decode_endpoint, state_from_pose
from aoe_idm.video_evaluation import calibration_shape, window_targets


def test_finite_window_and_shared_geometry():
    assert droid_windows(162) == [(0, 81), (80, 81), (160, 2)]
    assert canonicalize_anchor_sequence is canonical.canonicalize_anchor_sequence


def test_resized_video_preserves_source_calibration_and_replay(tmp_path):
    path = tmp_path / "pose.npz"
    intrinsic = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
    position = np.zeros((3, 2, 3))
    position[:, :, 2] = 1.
    position[2, 0] = [0.2, 0., 1.25]
    rot = np.tile(np.eye(3), (3, 2, 1, 1))
    np.savez(path, intrinsic=intrinsic, world_to_camera=np.eye(4), position=position,
             rotation=rot, grip=np.zeros((3, 2)), frame_arm_mask=np.array([[1, 1], [1, 1], [1, 0]]),
             image_height=240, image_width=320)
    png = tmp_path / "anchor.png"
    Image.new("RGB", (320, 240), color=(255, 0, 0)).save(png)
    row = dict(clip_start=1, max_pairs=1, sidecar_path=str(path), condition_path=str(png))
    assert calibration_shape(row) == (240, 320)
    row.update(image_height=480, image_width=832)
    actions, _, masks = window_targets(row, 1)
    torch.testing.assert_close(actions[0, 0, :4], torch.tensor([0., 0., 0.2, 0.]))
    assert masks.tolist() == [[1., 0.]]
    next_pos, _ = decode_endpoint(actions[0].numpy(), position[1], rot[1], False, intrinsic, np.eye(4), 240, 320)
    np.testing.assert_allclose(next_pos, position[2], atol=1e-6)
    assert not state_from_pose(position[1], rot[1], dual=False)[0, 9:].any()
    with pytest.raises(ValueError, match="Truncated"):
        window_targets(dict(row, clip_start=2), 1)


def test_empty_holdout_fraction_and_duplicate_episode_rejection():
    script = Path(__file__).parents[1] / "tools" / "build_alignment_manifest.py"
    spec = importlib.util.spec_from_file_location("manifest", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [dict(task_id="task", domain="libero_90", episode_id=i) for i in range(4)]
    module.assign_splits(rows, 1, 0, 0)
    assert all(row["split"] == "train" and row["task_exposure"] == "seen" for row in rows)
    with pytest.raises(ValueError, match="Repeated"):
        module.assign_splits(rows + rows, 1, 0.1, 0.1)
