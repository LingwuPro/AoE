"""Collect absolute end-effector geometry for isolated Cosmos preparation."""

from __future__ import annotations

import argparse
import importlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import yaml
from scipy.spatial.transform import Rotation


class UrdfKinematics:
    # Inputs are an Aloha URDF and root pose [7]; output is a reusable FK solver.
    def __init__(self, urdf_path: Path, root_pose: list[float]):
        root = ET.parse(urdf_path).getroot()
        self.joints = {joint.attrib["name"]: joint for joint in root.findall("joint")}
        self.parent_joint = {joint.find("child").attrib["link"]: joint for joint in self.joints.values()}
        self.root_transform = np.eye(4, dtype=np.float64)
        self.root_transform[:3, 3] = np.asarray(root_pose[:3], dtype=np.float64)
        quaternion = np.asarray(root_pose[3:7], dtype=np.float64)
        quaternion /= np.linalg.norm(quaternion)
        self.root_transform[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()

    # Input is one joint name; output is its root-to-joint XML chain [J].
    def _chain(self, joint_name: str) -> list[ET.Element]:
        """Trace a URDF chain through child-link ownership."""
        chain = [self.joints[joint_name]]
        parent_link = chain[-1].find("parent").attrib["link"]
        while parent_link in self.parent_joint:
            chain.append(self.parent_joint[parent_link])
            parent_link = chain[-1].find("parent").attrib["link"]
        return list(reversed(chain))

    # Inputs are named joint values [J] and end joint; output is world transform [4,4].
    def forward(self, values: dict[str, float], joint_name: str) -> np.ndarray:
        """Evaluate fixed and revolute URDF transforms in declared order."""
        transform = self.root_transform.copy()
        for joint in self._chain(joint_name):
            origin = joint.find("origin")
            local = np.eye(4, dtype=np.float64)
            if origin is not None:
                local[:3, 3] = np.fromstring(origin.attrib.get("xyz", "0 0 0"), sep=" ")
                local[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.attrib.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            transform = transform @ local
            if joint.attrib["type"] in ("revolute", "continuous"):
                axis_node = joint.find("axis")
                axis = np.fromstring(axis_node.attrib.get("xyz", "1 0 0"), sep=" ")
                motion = np.eye(4, dtype=np.float64)
                motion[:3, :3] = Rotation.from_rotvec(axis * values[joint.attrib["name"]]).as_matrix()
                transform = transform @ motion
        return transform


# Input is a parquet list column; output is a dense float array [T,D].
def dense_column(table: Any, name: str) -> np.ndarray:
    """Convert a fixed-size-list Arrow column into a dense array."""
    return np.asarray(table.column(name).to_pylist(), dtype=np.float32)


# Inputs are repository metadata and episode id; output is the source parquet path.
def parquet_path(repo: Path, info: dict[str, Any], episode_index: int) -> Path:
    """Resolve a LeRobot chunked parquet path."""
    chunk = episode_index // int(info["chunks_size"])
    return repo / str(info["data_path"]).format(episode_chunk=chunk, episode_index=episode_index)


# Inputs are repository metadata, episode id, and camera key; output is the source mp4 path.
def video_path(repo: Path, info: dict[str, Any], episode_index: int, key: str) -> Path:
    """Resolve a LeRobot chunked video path."""
    chunk = episode_index // int(info["chunks_size"])
    return repo / str(info["video_path"]).format(
        episode_chunk=chunk, episode_index=episode_index, video_key=key
    )


# Inputs are camera axes/FOV/image size; outputs are K [3,3] and world-to-camera [4,4].
def camera_matrices(
    position: np.ndarray,
    forward: np.ndarray,
    left: np.ndarray,
    fovy_degrees: float,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build fixed-camera matrices in OpenCV coordinates."""
    forward = forward / np.linalg.norm(forward)
    left = left / np.linalg.norm(left)
    up = np.cross(forward, left)
    up /= np.linalg.norm(up)
    world_to_camera = np.eye(4, dtype=np.float32)
    world_to_camera[:3, :3] = np.stack((-left, -up, forward), axis=0)
    world_to_camera[:3, 3] = -world_to_camera[:3, :3] @ position
    focal = 0.5 * height / np.tan(np.deg2rad(fovy_degrees) / 2.0)
    intrinsic = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    return intrinsic.astype(np.float32), world_to_camera


# Inputs are LIBERO suite/task/image size; outputs are K [3,3] and world-to-camera [4,4].
def libero_calibration(suite: str, task_index: int, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the task-specific camera after benchmark environment setup."""
    benchmark_module = importlib.import_module("libero.libero.benchmark")
    env_module = importlib.import_module("libero.libero.envs")
    benchmark_instance = benchmark_module.get_benchmark_dict()[suite]()
    environment = env_module.OffScreenRenderEnv(
        bddl_file_name=benchmark_instance.get_task_bddl_file_path(task_index),
        camera_heights=height,
        camera_widths=width,
    )
    environment.reset()
    simulation = environment.env.sim
    camera_id = simulation.model.camera_name2id("agentview")
    camera_to_world_gl = np.eye(4, dtype=np.float64)
    camera_to_world_gl[:3, :3] = simulation.data.cam_xmat[camera_id].reshape(3, 3)
    camera_to_world_gl[:3, 3] = simulation.data.cam_xpos[camera_id]
    world_to_camera = np.linalg.inv(camera_to_world_gl @ np.diag([1.0, -1.0, -1.0, 1.0]))
    fovy = float(simulation.model.cam_fovy[camera_id])
    focal = 0.5 * height / np.tan(np.deg2rad(fovy) / 2.0)
    intrinsic = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])
    environment.close()
    return intrinsic.astype(np.float32), world_to_camera.astype(np.float32)


# Inputs are an output path and aligned geometry arrays; output is one compressed pose sidecar.
def save_sidecar(
    path: Path,
    position: np.ndarray,
    rotation: np.ndarray,
    grip: np.ndarray,
    arm_mask: np.ndarray,
    intrinsic: np.ndarray,
    world_to_camera: np.ndarray,
    height: int,
    width: int,
) -> None:
    """Persist the exact arrays consumed by Cosmos canonicalization."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        position=position,
        rotation=rotation,
        grip=grip,
        arm_mask=arm_mask,
        intrinsic=intrinsic,
        world_to_camera=world_to_camera,
        image_height=np.int64(height),
        image_width=np.int64(width),
    )


# Inputs are a LIBERO source/output root; output is one trajectory row per episode.
def collect_libero(source_root: Path, output_root: Path) -> list[dict[str, Any]]:
    """Convert LIBERO Cartesian state and per-task camera calibration."""
    rows: list[dict[str, Any]] = []
    calibration_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for repo in sorted(source_root.resolve().glob("libero_*_no_noops_1.0.0_lerobot")):
        suite = repo.name.split("_no_noops", maxsplit=1)[0]
        info = json.loads((repo / "meta" / "info.json").read_text(encoding="utf-8"))
        task_rows = [json.loads(line) for line in (repo / "meta" / "tasks.jsonl").read_text().splitlines()]
        tasks = {int(row["task_index"]): str(row["task"]) for row in task_rows}
        episodes = [json.loads(line) for line in (repo / "meta" / "episodes.jsonl").read_text().splitlines()]
        print(json.dumps({"stage": "collect_libero", "suite": suite, "episodes": len(episodes)}), flush=True)
        feature = info["features"]["observation.images.image"]
        height, width = int(feature["shape"][0]), int(feature["shape"][1])
        for episode_number, episode in enumerate(episodes, start=1):
            episode_index = int(episode["episode_index"])
            table = pq.read_table(parquet_path(repo, info, episode_index))
            state = dense_column(table, "observation.state")
            task_index = int(table.column("task_index")[0].as_py())
            key = (suite, task_index)
            if key not in calibration_cache:
                print(json.dumps({"stage": "calibrate_libero", "suite": suite, "task": task_index}), flush=True)
                calibration_cache[key] = libero_calibration(suite, task_index, height, width)
            intrinsic, world_to_camera = calibration_cache[key]
            position = np.zeros((len(state), 2, 3), dtype=np.float32)
            rotation = np.tile(np.eye(3, dtype=np.float32), (len(state), 2, 1, 1))
            grip = np.zeros((len(state), 2), dtype=np.float32)
            arm_mask = np.zeros((len(state), 2), dtype=np.float32)
            position[:, 0] = state[:, :3]
            rotation[:, 0] = Rotation.from_rotvec(state[:, 3:6]).as_matrix().astype(np.float32)
            grip[:, 0] = state[:, 6]
            arm_mask[:, 0] = 1.0
            sidecar = output_root / "poses" / suite / f"episode_{episode_index:06d}.npz"
            save_sidecar(sidecar, position, rotation, grip, arm_mask, intrinsic, world_to_camera, height, width)
            rows.append(
                {
                    "repo_root": str(repo),
                    "episode_index": episode_index,
                    "episode_id": f"{suite}:{episode_index}",
                    "domain": suite,
                    "task_id": f"{suite}:{task_index:02d}",
                    "instruction": tasks[task_index],
                    "length": len(state),
                    "fps": float(info["fps"]),
                    "video_path": str(video_path(repo, info, episode_index, "observation.images.image")),
                    "pose_sidecar_path": str(sidecar.resolve()),
                }
            )
            if episode_number % 50 == 0 or episode_number == len(episodes):
                print(
                    json.dumps({"stage": "collect_libero", "suite": suite, "completed": episode_number}),
                    flush=True,
                )
    return rows


# Inputs are URDF kinematics/config/qpos [T,14]; outputs are pose arrays for both arms.
def robotwin_poses(
    kinematics: UrdfKinematics, config: dict[str, Any], qpos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Aloha joints to the dual absolute end-effector geometry seen in video."""
    joint_names = list(config["arm_joints_name"][0]) + list(config["arm_joints_name"][1])
    end_joints = [str(config["ee_joints"][0]), str(config["ee_joints"][1])]
    global_rotation = np.asarray(config["global_trans_matrix"], dtype=np.float64)
    delta_rotation = np.asarray(config["delta_matrix"], dtype=np.float64)
    gripper_rotation = global_rotation @ delta_rotation
    gripper_offset = np.asarray([float(config["gripper_bias"]) - 0.12, 0.0, 0.0])
    positions = np.zeros((len(qpos), 2, 3), dtype=np.float32)
    rotations = np.zeros((len(qpos), 2, 3, 3), dtype=np.float32)
    for frame_index, frame in enumerate(qpos):
        values = {name: float(value) for name, value in zip(joint_names[:6], frame[:6])}
        values.update({name: float(value) for name, value in zip(joint_names[6:], frame[7:13])})
        for arm_index, end_joint in enumerate(end_joints):
            transform = kinematics.forward(values, end_joint)
            rotation = transform[:3, :3] @ gripper_rotation
            positions[frame_index, arm_index] = transform[:3, 3] + rotation @ gripper_offset
            rotations[frame_index, arm_index] = rotation
    return positions, rotations, qpos[:, [6, 13]].astype(np.float32)


# Inputs are a RoboTwin source/env/output root; output is one trajectory row per episode.
def collect_robotwin(
    source_root: Path,
    robotwin_root: Path,
    output_root: Path,
    selected_tasks: set[str] | None = None,
    episodes_per_task: int = 0,
) -> list[dict[str, Any]]:
    """Convert Clean and Randomized Aloha trajectories through independent URDF FK."""
    embodiment_map = yaml.safe_load((robotwin_root / "task_config" / "_embodiment_config.yml").read_text())
    embodiment_dir = robotwin_root / str(embodiment_map["aloha-agilex"]["file_path"])
    config = yaml.safe_load((embodiment_dir / "config.yml").read_text())
    kinematics = UrdfKinematics(embodiment_dir / str(config["urdf_path"]), list(config["robot_pose"][0]))
    camera_info = next(item for item in config["static_camera_list"] if item["name"] == "head_camera")
    camera_types = yaml.safe_load((robotwin_root / "task_config" / "_camera_config.yml").read_text())
    fovy = float(camera_types[str(camera_info["type"])]["fovy"])
    rows: list[dict[str, Any]] = []
    for source_domain, domain in (("Clean", "robotwin_clean"), ("Randomized", "robotwin_random")):
        domain_root = (source_root / source_domain).resolve()
        if selected_tasks is not None:
            for task in sorted(selected_tasks):
                repo = domain_root / task
                if not (repo / "meta" / "info.json").is_file() or not (repo / "data").is_dir() or not (repo / "videos").is_dir():
                    raise FileNotFoundError(f"incomplete RoboTwin source for {source_domain}/{task}: {repo}")
        for repo in sorted(domain_root.iterdir()):
            if selected_tasks is not None and repo.name not in selected_tasks:
                continue
            if not (repo / "meta" / "info.json").is_file():
                continue
            info = json.loads((repo / "meta" / "info.json").read_text())
            feature = info["features"]["observation.images.cam_high"]
            height, width = int(feature["shape"][1]), int(feature["shape"][2])
            intrinsic, world_to_camera = camera_matrices(
                np.asarray(camera_info["position"], dtype=np.float32),
                np.asarray(camera_info["forward"], dtype=np.float32),
                np.asarray(camera_info["left"], dtype=np.float32),
                fovy,
                height,
                width,
            )
            episodes = [json.loads(line) for line in (repo / "meta" / "episodes.jsonl").read_text().splitlines()]
            if episodes_per_task > 0:
                episodes = episodes[:episodes_per_task]
            for episode in episodes:
                episode_index = int(episode["episode_index"])
                table = pq.read_table(parquet_path(repo, info, episode_index))
                qpos = dense_column(table, "observation.state")
                position, rotation, grip = robotwin_poses(kinematics, config, qpos)
                arm_mask = np.ones((len(qpos), 2), dtype=np.float32)
                sidecar = output_root / "poses" / domain / repo.name / f"episode_{episode_index:06d}.npz"
                save_sidecar(sidecar, position, rotation, grip, arm_mask, intrinsic, world_to_camera, height, width)
                rows.append(
                    {
                        "repo_root": str(repo),
                        "episode_index": episode_index,
                        "episode_id": f"{domain}:{repo.name}:{episode_index}",
                        "domain": domain,
                        "task_id": repo.name,
                        "instruction": str(episode["tasks"][0]),
                        "length": len(qpos),
                        "fps": float(info["fps"]),
                        "video_path": str(video_path(repo, info, episode_index, "observation.images.cam_high")),
                        "pose_sidecar_path": str(sidecar.resolve()),
                    }
                )
    return rows


# Input is CLI benchmark/source/output paths; output is a geometry JSONL index.
def main() -> None:
    """Collect new-project geometry while leaving source datasets unchanged."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("libero", "robotwin"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--robotwin-root", type=Path)
    parser.add_argument("--task-list", type=Path)
    parser.add_argument("--episodes-per-task", type=int, default=0)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if args.benchmark == "libero":
        rows = collect_libero(args.source_root, args.output_root)
    else:
        if args.robotwin_root is None:
            raise ValueError("--robotwin-root is required for RoboTwin FK")
        selected_tasks = None
        if args.task_list is not None:
            selected_tasks = {line.strip() for line in args.task_list.read_text(encoding="utf-8").splitlines() if line.strip()}
            if len(selected_tasks) not in {25, 50}:
                raise ValueError(f"RoboTwin task list must contain one fold (25) or both folds (50), got {len(selected_tasks)}")
        rows = collect_robotwin(
            args.source_root,
            args.robotwin_root,
            args.output_root,
            selected_tasks,
            args.episodes_per_task,
        )
    if not rows:
        raise ValueError(f"No {args.benchmark} trajectories found in {args.source_root}")
    index_path = args.output_root / f"{args.benchmark}_index.jsonl"
    with index_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"benchmark": args.benchmark, "episodes": len(rows), "index": str(index_path)}))


if __name__ == "__main__":
    main()
