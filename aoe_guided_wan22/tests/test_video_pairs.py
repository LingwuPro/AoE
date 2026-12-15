"""Exercise the training dataset with a short final window and a mock video reader."""

import json
import sys
from types import SimpleNamespace

import numpy as np

from aoe_guided_wan22.alignment import WAN_PROFILE
from aoe_guided_wan22.pair_dataset import CanonicalPairDataset


def test_window_offsets_and_source_calibration(tmp_path, monkeypatch):
    frames = WAN_PROFILE.source_frames + 1
    position = np.zeros((frames, 2, 3))
    position[:, :, 2] = 1
    position[2, 0, 0] = 0.20
    np.savez(
        tmp_path / "pose.npz",
        intrinsic=np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]]),
        world_to_camera=np.eye(4),
        position=position,
        rotation=np.tile(np.eye(3), (frames, 2, 1, 1)),
        grip=np.zeros((frames, 2)),
        frame_arm_mask=np.ones((frames, 2)),
        image_height=240,
        image_width=320,
    )
    video = tmp_path / "clip.mp4"
    video.touch()
    row = dict(domain="libero", task="move", split="train", episode_id=0, profile=WAN_PROFILE.name,
               video_path=video.name, sidecar_path="pose.npz", length=frames)
    manifest = tmp_path / "alignment.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    calls = []

    class Reader:
        def __init__(self, path, **kwargs):
            assert path == str(video)

        def get_batch(self, ids):
            calls.append(ids)
            return SimpleNamespace(asnumpy=lambda: np.zeros((2, 24, 32, 3), dtype=np.uint8))

    monkeypatch.setitem(sys.modules, "decord", SimpleNamespace(VideoReader=Reader, cpu=int))
    dataset = CanonicalPairDataset(manifest, "train")
    assert len(dataset) == 2
    assert dataset.frame_pair_count == frames - 1
    dataset[0]
    dataset.set_epoch(1)
    pair = dataset[0]
    assert pair["start_image"].shape == (3, 224, 224)
    np.testing.assert_allclose(pair["action"][0, :4].numpy(), [0, 0, 0.25, 0])
    dataset[1]
    assert calls == [[0, 1], [0, 2], [frames - 2, frames - 1]]
