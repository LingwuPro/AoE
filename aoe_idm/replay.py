"""Convert a generated video into control-rate simulator targets from a recorded reset."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from .canonical import matrix_to_rotation_6d


def state_from_pose(position: np.ndarray, rotation: np.ndarray, dual: bool) -> torch.Tensor:
    """Pack world-frame starting poses and zero the absent second arm."""
    r6 = matrix_to_rotation_6d(torch.as_tensor(rotation, dtype=torch.float32))
    state = torch.cat([r6, torch.as_tensor(position, dtype=torch.float32)], dim=-1)
    if not dual:
        state[1].zero_()
    return state.reshape(1, 18)


def decode_endpoint(action, position, rotation, dual, intrinsic, extrinsic, height, width):
    """Use the same calibration and depth inverse as the standalone geometry toolkit."""
    from canonical_action.core.geometry import absuv_dz_to_abs, make_se3

    next_pos, next_rot = position.copy(), rotation.copy()
    for arm in range(2 if dual else 1):
        start = make_se3(rotation[arm], position[arm])
        pose, _ = absuv_dz_to_abs(action[arm], start, intrinsic, extrinsic, height, width)
        next_pos[arm], next_rot[arm] = pose[:3, 3], pose[:3, :3]
    return next_pos, next_rot


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset-bundle", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--teacher-checkpoint", required=True, type=Path)
    parser.add_argument("--teacher-manifest", type=Path, default=os.getenv("AOE_TEACHER_MANIFEST") or None)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--control-hz", type=float, required=True)
    parser.add_argument("--grip-threshold", type=float)
    parser.add_argument("--close-below", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.stride < 1 or not np.isfinite([args.fps, args.control_hz]).all() or min(args.fps, args.control_hz) <= 0:
        parser.error("A positive stride, video frame rate and control rate are required")
    from decord import VideoReader, cpu
    from scipy.spatial.transform import Rotation

    from .inference import sample_canonical_action
    from .teacher import FrozenAoETeacher, inference_dtype

    reader = VideoReader(str(args.video), ctx=cpu())
    if len(reader) < 2 or abs(reader.get_avg_fps() - args.fps) > 0.05:
        raise ValueError("Expected at least two frames at the requested video rate")
    with np.load(args.reset_bundle) as reset:
        intrinsic, extrinsic = reset["K"], reset["E"]
        start_frame = reset["ext"][0]
        height, width = start_frame.shape[:2]
        dual = "L_pos" in reset
        if dual:
            pos = np.stack([reset[key + "_pos"][0] for key in ("L", "R")])
            rot = np.stack([reset[key + "_rot"][0] for key in ("L", "R")])
        else:
            if args.grip_threshold is None or not np.isfinite(args.grip_threshold):
                parser.error("LIBERO requires --grip-threshold in the checkpoint's gripper convention")
            pos = np.stack([reset["ee_pos"][0], np.zeros(3)])
            rot = np.stack([reset["ee_rot"][0], np.eye(3)])
    device = torch.device(args.device)
    dtype = inference_dtype(device)
    teacher = FrozenAoETeacher.from_files(args.teacher_checkpoint, args.teacher_manifest, device, dtype)
    anchors = list(range(0, len(reader), args.stride))
    if anchors[-1] != len(reader) - 1:
        anchors.append(len(reader) - 1)
    poses, rotations, grips, times = [], [], [], []
    for start, end in zip(anchors, anchors[1:]):
        frames = torch.from_numpy(reader.get_batch([start, end]).asnumpy()).permute(0, 3, 1, 2)
        frames = frames.to(device=device, dtype=dtype) / 255
        state = state_from_pose(pos, rot, dual)
        pred = sample_canonical_action(teacher, frames[:1], frames[1:], state.to(frames), seed=args.seed + start)
        action = pred[0].float().cpu().numpy()
        next_pos, next_rot = decode_endpoint(action, pos, rot, dual, intrinsic, extrinsic, height, width)
        tick0, tick1 = (round(t * args.control_hz / args.fps) for t in (start, end))
        increment = Rotation.from_matrix(next_rot @ rot.transpose(0, 2, 1)).as_rotvec()
        for tick in range(tick0 + 1, tick1 + 1):
            fraction = (tick - tick0) / (tick1 - tick0)
            poses.append(pos + fraction * (next_pos - pos))
            rotations.append(Rotation.from_rotvec(fraction * increment).as_matrix() @ rot)
            grips.append(action[:, 11])
            times.append(end)
        pos, rot = next_pos, next_rot
    if not times:
        raise ValueError("Replay has no control ticks")
    pos, rot, grip = np.asarray(poses), np.asarray(rotations), np.asarray(grips)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if dual:
        result = {}
        for i, arm in enumerate(("L", "R")):
            result[arm + "_pos"] = pos[:, i]
            result[arm + "_quat"] = Rotation.from_matrix(rot[:, i]).as_quat()[:, [3, 0, 1, 2]]
            result[arm + "_g"] = np.clip(grip[:, i], 0, 1)
    else:
        closed = grip[:, 0] < args.grip_threshold if args.close_below else grip[:, 0] >= args.grip_threshold
        result = dict(tgt_pos=pos[:, 0], tgt_rot=rot[:, 0], grip=np.where(closed, 1.0, -1.0), frames=times)
    np.savez(args.output, **result, stride=args.stride, fps=args.fps, control_hz=args.control_hz)


if __name__ == "__main__":
    main()
