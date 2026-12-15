"""Round trips across the NumPy replay code and the PyTorch teacher API."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from aoe_idm.canonical import CameraCalibration, canonicalize_pose_pair
from canonical_action.core import geometry as geo
from canonical_action.dreamgen import gen_dream_targets as dreams
from canonical_action.dreamgen.make_neural_traj import calibration_hw
from canonical_action.eval_sim import score_sim
from canonical_action.eval_sim.dump_io import write_episode
from canonical_action.predict import predict_pairs


@pytest.mark.parametrize("rot_frame", ["base", "camera"])
def test_absuv_inverts_on_non_square_camera(rot_frame):
    K = np.array([[400., 0., 315.], [0., 480., 229.], [0., 0., 1.]])
    E = geo.make_se3(Rotation.from_rotvec([.2, -.1, .5]).as_matrix(), [.1, -.4, 1.3])
    r0, r1 = Rotation.from_rotvec([[.7, .3, -.1], [.8, -.6, .2]]).as_matrix()
    start = geo.make_se3(r0, [.09, -.3, .2])
    end = geo.make_se3(r1, [.25, .12, .53])
    args = K, E, 480, 640, 92., 1.6, rot_frame
    label = geo.abs_pair_to_absuv_dz(start, end, .04, *args)
    if rot_frame == "base":
        def arms(value):
            return torch.as_tensor(value)[None, None].expand(1, 2, *value.shape)

        camera = CameraCalibration(torch.from_numpy(K), torch.from_numpy(E), 480, 640)
        action, _, _ = canonicalize_pose_pair(
            arms(start[:3, 3]), arms(end[:3, 3]), arms(r0), arms(r1),
            torch.full((1, 2), .04, dtype=torch.float64), camera, torch.ones(1, 2),
            unit_px=92., z_scale=1.6,
        )
        np.testing.assert_allclose(action[0, 0], label, atol=1e-12)
    label[:2] += .2  # absolute endpoint reconstruction is independent of start UV
    recovered, grip = geo.absuv_dz_to_abs(label, start, *args)
    np.testing.assert_allclose(recovered, end, atol=1e-12)
    assert grip == .04


@pytest.mark.parametrize("ratio", [2., -2., 3., np.nan, np.inf])
def test_impossible_depth_rejected(ratio):
    with pytest.raises(ValueError):
        geo.recover_depth(1., ratio, np.eye(3), unit_px=1.)


def test_invalid_rotation_rejected():
    pose = geo.make_se3(np.eye(3), [0, 0, 1])
    action = np.zeros(12)
    action[[5, 8]] = 1.
    with pytest.raises(ValueError, match="Rotation"):
        geo.absuv_dz_to_abs(action, pose, np.eye(3), np.eye(4), 2, 2)


def test_pair_reader_routes_single_arm_and_integrates_flow():
    from aoe_idm.teacher import FrozenAoETeacher

    class Expert(torch.nn.Module):
        def predict_velocity(self, vision, action, state, tau):
            assert state[:, :9].count_nonzero() == 0
            assert torch.equal(state[:, 9:], torch.ones_like(state[:, 9:]))
            target = torch.zeros_like(action)
            target[:, 1, 0] = vision
            return (target - action) / (1 - tau[:, None, None])

    class Miniature(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.expert = Expert()

        def vision(self, first, last):
            return (last - first).mean(dim=(1, 2, 3))

    frames = np.stack([np.full((8, 7, 3), x, np.uint8) for x in (0, 255, 0)])
    action = predict_pairs(FrozenAoETeacher(Miniature()), frames, [(0, 1), (1, 2)],
                           np.ones((2, 9)), arm_slot=1, chunk=1)
    assert action.shape == (2, 12)
    np.testing.assert_allclose(action[:, 0], [1., -1.], atol=1e-5)


def test_dream_projection_uses_calibration_resolution(tmp_path, monkeypatch):
    frames = np.zeros((3, 30, 30, 3), dtype=np.uint8)
    k = np.array([[120., 0., 60.], [0., 120., 60.], [0., 0., 1.]])
    pos = np.array([[0., 0., 1.], [.1, -.1, 1.5], [.05, .01, .8]])
    poses = [geo.make_se3(np.eye(3), p) for p in pos]
    labels = np.stack([geo.abs_pair_to_absuv_dz(a, b, .01, k, np.eye(4), 120, 120)
                       for a, b in zip(poses, poses[1:])])
    sidecar = dict(frames=frames, K=k, E=np.eye(4), anchor_pos=pos[0], anchor_rot=np.eye(3),
                   calibration_hw=calibration_hw({"resolution": 120}, frames), anchor_grip=.04)
    monkeypatch.setattr(dreams, "_predict_deltas", lambda *args, **kwargs: labels)
    monkeypatch.setattr(dreams, "_resize_u8", lambda frame, size: frame)
    dreams.label_one(None, dict(unit_px=80., img_size=224), "cpu", sidecar, tmp_path, 1, 0, name="trial")
    with np.load(tmp_path / "trial.npz") as target:
        np.testing.assert_allclose(target["tgt_pos"], pos, atol=1e-10)


def test_offline_scorer_uses_arm_and_original_image_dimensions(tmp_path, monkeypatch):
    from aoe_idm import inference

    frames = np.zeros((2, 80, 160, 3), np.uint8)
    write_episode(tmp_path, "sim", "case", 0, frames, frames, np.zeros((2, 3)),
                  np.stack([np.eye(3)] * 2), arm=1)
    pack = score_sim.build_pairs(tmp_path, 1, (16, 16), 0)["sim/case"]
    labels = torch.zeros(1, 2, 12)
    labels[0, 1, 2:5] = torch.tensor([.25, .5, .75])
    labels[0, 1, 5:11] = torch.tensor([1., 0., 0., 0., 1., 0.])
    monkeypatch.setattr(inference, "sample_canonical_action", lambda *args, **kwargs: labels)
    dp, rotation = score_sim._predict(None, pack, torch.device("cpu"), False)
    np.testing.assert_allclose(dp, [[.25, .25, .75]])
    np.testing.assert_allclose(rotation[0], geo.rot6d_encode(np.eye(3)))


def test_dump_export_round_trip_with_teacher_reader(tmp_path):
    from canonical_action.data.export_pairs import export_pairs
    from aoe_idm.pair_dataset import CanonicalPairDataset

    frames = np.zeros((3, 80, 160, 3), np.uint8)
    frames[2] = 255
    positions = np.array([[0., 0., 1.], [.1, 0., 1.], [.2, 0., 1.]])
    K = np.array([[80., 0., 80.], [0., 80., 40.], [0., 0., 1.]])
    train, val, output = (tmp_path / d for d in ("train", "val", "pairs"))
    for episode, root in enumerate([train, val]):
        write_episode(root, "sim", "case", episode, frames, frames, positions,
                      np.stack([np.eye(3)] * 3), np.array([.04, .03, .01]),
                      arm=1, ext_K=K, ext_E=np.eye(4))
    with pytest.raises(ValueError, match="both train and val"):
        export_pairs(train, train, output, 2)
    assert not output.exists()
    assert export_pairs(train, val, output, 2) == {"train": 1, "val": 1}
    for split in ["train", "val"]:
        sample = CanonicalPairDataset(output / "pairs.jsonl", split)[0]
        assert sample["arm_mask"].tolist() == [0., 1.]
        assert sample["action"][1, 2] == pytest.approx(.2)
        assert sample["action"][1, -1] == pytest.approx(.01)
        assert sample["state"][:9].count_nonzero() == 0
        assert sample["start_image"].max() == 0
        assert sample["future_image"].min().item() == pytest.approx(1.)
    with pytest.raises(FileExistsError):
        export_pairs(train, val, output, 2)
