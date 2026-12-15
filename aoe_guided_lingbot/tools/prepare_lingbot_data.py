"""Create a fresh LingBot latent dataset and exactly aligned canonical AoE sidecars."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import imageio_ffmpeg
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from einops import rearrange
from transformers import T5TokenizerFast, UMT5EncoderModel

from aoe_guided_lingbot.canonical import CameraCalibration, canonicalize_anchor_sequence

LIBERO_ACTION_SCHEMA = "libero_delta_xyz_axis_angle_gripper_v1"
LIBERO_ACTION_SCHEMA_METADATA_KEY = b"lingbot_action_schema"


@dataclass(frozen=True)
class PreparationProfile:
    action_per_frame: int
    height: int
    width: int
    camera_keys: tuple[str, ...]


class StreamingVAE:
    # Input is a frozen Wan VAE; output is a stateful causal encoder wrapper.
    def __init__(self, vae: AutoencoderKLWan):
        self.vae = vae
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        count = sum(module.__class__.__name__ == "WanCausalConv3d" for module in self.encoder.modules())
        self.cache_count = int(vae._cached_conv_counts["encoder"]) if hasattr(vae, "_cached_conv_counts") else count
        self.clear_cache()

    # Input is none; output is an empty causal encoder cache [N].
    def clear_cache(self) -> None:
        """Reset every streaming convolution cache slot."""
        self.feature_cache: list[torch.Tensor | None] = [None] * self.cache_count

    # Input is video [B,3,T,H,W]; output is posterior moments [B,2C,F,H',W'].
    def encode_chunk(self, video: torch.Tensor) -> torch.Tensor:
        """Run the native causal encoder with persistent temporal caches."""
        patch_size = self.vae.config.patch_size
        if patch_size is not None and patch_size != 1:
            batch, channels, frames, height, width = video.shape
            video = video.view(
                batch,
                channels,
                frames,
                height // patch_size,
                patch_size,
                width // patch_size,
                patch_size,
            )
            video = video.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
            video = video.view(
                batch,
                channels * patch_size * patch_size,
                frames,
                height // patch_size,
                width // patch_size,
            )
        feature_index = [0]
        encoded = self.encoder(video, feat_cache=self.feature_cache, feat_idx=feature_index)
        return self.quant_conv(encoded)


# Input is a benchmark name; output is its native LingBot preparation cadence/layout.
def preparation_profile(benchmark: str) -> PreparationProfile:
    """Keep each benchmark's official video and action timing unchanged."""
    if benchmark == "libero":
        return PreparationProfile(
            action_per_frame=4,
            height=128,
            width=128,
            camera_keys=("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"),
        )
    return PreparationProfile(
        action_per_frame=16,
        height=256,
        width=320,
        camera_keys=(
            "observation.images.cam_high",
            "observation.images.cam_left_wrist",
            "observation.images.cam_right_wrist",
        ),
    )


# Inputs are tokenizer/encoder and text; output is padded LingBot text embedding [512,D].
@torch.no_grad()
def encode_text(tokenizer: Any, text_encoder: torch.nn.Module, text: str, device: torch.device) -> torch.Tensor:
    """Follow the official LingBot prompt encoding and padding contract."""
    token_count = 512
    tokens = tokenizer(
        [text],
        padding="max_length",
        max_length=token_count,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    mask = tokens.attention_mask
    length = int(mask[0].sum())
    embedding = text_encoder(tokens.input_ids.to(device), mask.to(device)).last_hidden_state[0, :length]
    return F.pad(embedding, (0, 0, 0, token_count - length)).to(torch.bfloat16).cpu()


# Inputs are a damaged-but-readable mp4 and frame ids; output is uint8 RGB frames [T,H,W,3].
def decode_video_frames_ffmpeg(path: Path, frame_ids: list[int]) -> list[np.ndarray]:
    """Use ffmpeg error tolerance when PyAV rejects a recoverable AV1 packet."""
    reader = imageio_ffmpeg.read_frames(
        str(path),
        pix_fmt="rgb24",
        input_params=["-err_detect", "ignore_err"],
        output_params=["-fps_mode", "cfr"],
    )
    metadata = next(reader)
    width, height = metadata["size"]
    selected = []
    wanted_index = 0
    last_frame: bytes | None = None
    last_frame_index = -1
    try:
        for frame_index, frame in enumerate(reader):
            last_frame = frame
            last_frame_index = frame_index
            if frame_index != frame_ids[wanted_index]:
                continue
            selected.append(np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3))
            wanted_index += 1
            if wanted_index == len(frame_ids):
                break
    finally:
        reader.close()
    if (
        wanted_index == len(frame_ids) - 1
        and frame_ids[wanted_index] == last_frame_index + 1
        and last_frame is not None
    ):
        selected.append(np.frombuffer(last_frame, dtype=np.uint8).reshape(height, width, 3).copy())
    return selected


# Inputs are an mp4, selected frame ids, and target size; output is float RGB [T,3,H,W].
def load_resized_video_frames(path: Path, frame_ids: list[int], target_hw: tuple[int, int]) -> torch.Tensor:
    """Decode and bilinearly resize source frames without premature quantization."""
    selected = []
    wanted_index = 0
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame_index, frame in enumerate(container.decode(stream)):
                if frame_index != frame_ids[wanted_index]:
                    continue
                selected.append(frame.to_ndarray(format="rgb24"))
                wanted_index += 1
                if wanted_index == len(frame_ids):
                    break
    except av.error.InvalidDataError:
        selected = decode_video_frames_ffmpeg(path, frame_ids)
        wanted_index = len(selected)
    if wanted_index != len(frame_ids):
        raise ValueError(f"video ended before frame {frame_ids[wanted_index]}: {path}")
    frames = torch.from_numpy(np.stack(selected)).permute(0, 3, 1, 2)
    resized = F.interpolate(frames.float(), size=target_hw, mode="bilinear", align_corners=False)
    return resized.clamp(0, 255)


# Inputs are an mp4, selected frame ids, and target size; output is uint8 RGB [T,3,H,W].
def load_video_frames(path: Path, frame_ids: list[int], target_hw: tuple[int, int]) -> torch.Tensor:
    """Decode compact ground-truth frames for AoE sidecars."""
    return load_resized_video_frames(path, frame_ids, target_hw).to(torch.uint8)


# Inputs are a frozen Wan VAE and RGB [T,3,H,W]; output is normalized latent [F,H,W,C].
@torch.no_grad()
def encode_video_latent(
    streaming_vae: StreamingVAE,
    frames: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Use the official causal VAE encoder and latent normalization."""
    if (len(frames) - 1) % 4 != 0:
        raise ValueError("Wan streaming VAE expects 4k+1 input frames")
    streaming_vae.clear_cache()
    video = (frames.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=dtype) / 255.0) * 2.0 - 1.0
    chunks = [streaming_vae.encode_chunk(video[:, :, :1])]
    for start in range(1, video.shape[2], 4):
        chunks.append(streaming_vae.encode_chunk(video[:, :, start : start + 4]))
    encoded = torch.cat(chunks, dim=2)
    mean, _ = torch.chunk(encoded, 2, dim=1)
    vae = streaming_vae.vae
    latent_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=mean.dtype).view(1, -1, 1, 1, 1)
    latent_std = torch.tensor(vae.config.latents_std, device=device, dtype=mean.dtype).view(1, -1, 1, 1, 1)
    normalized = (mean - latent_mean) / latent_std
    return normalized[0].permute(1, 2, 3, 0).cpu().to(torch.bfloat16)


# Inputs are raw poses and selected latent source frames; output is pair-aligned AoE tensors.
def build_aoe_sidecar(raw_path: Path, frame_ids: list[int], external_frames: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pair the fixed window input with every real decoded future frame."""
    raw = np.load(raw_path)
    selected_ids = torch.tensor(frame_ids, dtype=torch.long)
    position = torch.from_numpy(raw["position"]).float()
    rotation = torch.from_numpy(raw["rotation"]).float()
    grip = torch.from_numpy(raw["grip"]).float()
    raw_mask = torch.from_numpy(raw["arm_mask"]).float()
    calibration = CameraCalibration(
        intrinsic=torch.from_numpy(raw["intrinsic"]).float(),
        world_to_camera=torch.from_numpy(raw["world_to_camera"]).float(),
        image_height=int(raw["image_height"]),
        image_width=int(raw["image_width"]),
    )
    action, state, mask = canonicalize_anchor_sequence(
        position[selected_ids],
        rotation[selected_ids],
        grip[selected_ids],
        calibration,
        raw_mask[selected_ids],
    )
    return {
        "start_image": external_frames[0],
        "future_image": external_frames[1:],
        "canonical_action": action,
        "state": state,
        "arm_mask": mask,
        "start_frame": selected_ids[0],
        "end_frame": selected_ids[1:],
        "pair_policy": "window_anchor_to_all_real_future_frames",
    }


# Inputs are a source 0/1 LIBERO parquet and destination; output uses -1=open,+1=close.
def convert_libero_action_parquet(source: Path, output: Path) -> None:
    """Materialize native LIBERO gripper commands without changing the source dataset."""
    if libero_action_parquet_is_native(output):
        return
    table = pq.read_table(source)
    action_index = table.schema.get_field_index("action")
    if action_index < 0:
        raise ValueError(f"action column is missing: {source}")
    action_array = table.column(action_index).combine_chunks()
    if not pa.types.is_fixed_size_list(action_array.type) or action_array.type.list_size != 7:
        raise ValueError(f"expected fixed-size 7D LIBERO actions in {source}, got {action_array.type}")
    actions = np.asarray(action_array.values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, 7).copy()
    source_gripper = actions[:, 6]
    binary = np.isclose(source_gripper, 0.0) | np.isclose(source_gripper, 1.0)
    if not np.all(binary):
        invalid = np.unique(source_gripper[~binary])[:8]
        raise ValueError(f"expected source gripper in {{0,1}} for {source}, got {invalid.tolist()}")
    actions[:, 6] = np.where(source_gripper > 0.5, -1.0, 1.0)
    converted = pa.FixedSizeListArray.from_arrays(pa.array(actions.reshape(-1), type=pa.float32()), 7)
    table = table.set_column(action_index, table.schema.field(action_index), converted)
    metadata = dict(table.schema.metadata or {})
    metadata[LIBERO_ACTION_SCHEMA_METADATA_KEY] = LIBERO_ACTION_SCHEMA.encode()
    table = table.replace_schema_metadata(metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(f".partial{output.suffix}")
    pq.write_table(table, staging)
    staging.replace(output)


# Input is a converted parquet path; output reports whether its embedded action schema is current.
def libero_action_parquet_is_native(path: Path) -> bool:
    """Use parquet metadata to prevent missing or double gripper conversion."""
    if not path.is_file():
        return False
    try:
        metadata = pq.read_schema(path).metadata or {}
    except (OSError, pa.ArrowException):
        return False
    return metadata.get(LIBERO_ACTION_SCHEMA_METADATA_KEY, b"").decode() == LIBERO_ACTION_SCHEMA


# Input is copied LeRobot statistics; output updates only the converted gripper statistics.
def convert_libero_action_stats(output_repo: Path) -> None:
    """Keep metadata consistent with the materialized -1/+1 gripper column."""
    stats_paths = [
        path
        for name in ("stats.json", "stats_gr00t.json")
        if (path := output_repo / "meta" / name).is_file()
    ]
    if not stats_paths:
        raise FileNotFoundError(f"LIBERO action statistics are missing under {output_repo / 'meta'}")
    for stats_path in stats_paths:
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        statistics = stats.get("statistics", stats)
        action_stats = statistics["action"]
        source_q01 = float(action_stats["q01"][6])
        source_q99 = float(action_stats["q99"][6])
        source_min = float(action_stats["min"][6])
        source_max = float(action_stats["max"][6])
        action_stats["mean"][6] = 1.0 - 2.0 * float(action_stats["mean"][6])
        action_stats["std"][6] = 2.0 * float(action_stats["std"][6])
        action_stats["min"][6] = 1.0 - 2.0 * source_max
        action_stats["max"][6] = 1.0 - 2.0 * source_min
        action_stats["q01"][6] = 1.0 - 2.0 * source_q99
        action_stats["q99"][6] = 1.0 - 2.0 * source_q01
        stats_path.write_text(json.dumps(stats, indent=4), encoding="utf-8")


# Inputs are a complete output repository and episodes; output records its native action contract.
def write_libero_action_schema(output_repo: Path, episodes: list[dict[str, Any]]) -> None:
    """Create the training-time fail-fast marker only after every episode is converted."""
    payload = {
        "schema": LIBERO_ACTION_SCHEMA,
        "dimensions": ["dx", "dy", "dz", "dax", "day", "daz", "gripper"],
        "gripper": {"open": -1.0, "close": 1.0},
        "parquet_files": len(episodes),
        "rows": sum(int(episode["length"]) for episode in episodes),
    }
    path = output_repo / "meta" / "action_schema.json"
    path.write_text(json.dumps(payload, indent=4), encoding="utf-8")


# Inputs are an immutable prepared cache directory and output link; output is a validated symlink.
def link_prepared_cache(source: Path, output: Path) -> None:
    """Reuse deterministic latent or AoE caches while keeping converted actions independent."""
    if not source.is_dir():
        raise FileNotFoundError(source)
    if output.is_symlink():
        if output.resolve() != source.resolve():
            raise ValueError(f"cache link points to {output.resolve()}, expected {source.resolve()}")
        return
    if output.exists():
        return
    os.symlink(source.resolve(), output)


# Inputs are source/output repositories and a data-link flag; output is fresh metadata/data/video layout.
def initialize_output_repo(source: Path, output: Path, link_data: bool) -> list[dict[str, Any]]:
    """Create new-project metadata while leaving the source LeRobot repository untouched."""
    output.mkdir(parents=True, exist_ok=True)
    if link_data and not (output / "data").exists():
        os.symlink((source / "data").resolve(), output / "data")
    if not link_data:
        if (output / "data").is_symlink():
            raise ValueError(f"refusing to materialize converted actions through a symlink: {output / 'data'}")
        (output / "data").mkdir(parents=True, exist_ok=True)
    if not (output / "videos").exists():
        os.symlink((source / "videos").resolve(), output / "videos")
    shutil.copytree(source / "meta", output / "meta", dirs_exist_ok=True)
    with (source / "meta" / "episodes.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# Inputs are a serializable payload and destination; output is one atomically replaced torch artifact.
def save_torch_atomic(payload: Any, output: Path) -> None:
    """Prevent interrupted workers from exposing incomplete torch archives."""
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_suffix(f".partial{output.suffix}")
    torch.save(payload, staging)
    staging.replace(output)


# Input is an AoE sidecar path; output reports whether the complete alignment payload is readable.
def valid_aoe_sidecar(path: Path) -> bool:
    """Reject incomplete or obsolete sidecars before treating an episode as prepared."""
    if not path.is_file():
        return False
    try:
        sidecar = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except (EOFError, OSError, pickle.UnpicklingError, RuntimeError):
        return False
    if not isinstance(sidecar, dict) or sidecar.get("pair_policy") != "window_anchor_to_all_real_future_frames":
        return False
    required = ("canonical_action", "start_image", "future_image", "state", "arm_mask")
    return all(key in sidecar for key in required)


# Inputs are benchmark/native camera keys; output maps output latent keys to source video keys.
def camera_key_mapping(benchmark: str, camera_keys: list[str]) -> list[tuple[str, str]]:
    """Keep official LingBot latent names while reading the actual source video names."""
    if benchmark == "libero":
        source_keys = ["observation.images.image", "observation.images.wrist_image"]
        return list(zip(camera_keys, source_keys))
    return [(key, key) for key in camera_keys]


# Inputs are an output repo, episode metadata, camera keys, and benchmark; output is whether all episode artifacts exist.
def episode_is_prepared(
    output_repo: Path,
    episode_index: int,
    length: int,
    chunk: int,
    camera_keys: list[str],
    benchmark: str,
    info: dict[str, Any],
    refresh_aoe_sidecars: bool,
) -> bool:
    """Skip only episodes whose latent, AoE, and converted action artifacts are complete."""
    if refresh_aoe_sidecars:
        return False
    latent_paths = [
        output_repo / "latents" / f"chunk-{chunk:03d}" / key / f"episode_{episode_index:06d}_0_{length}.pth"
        for key in camera_keys
    ]
    aoe_path = output_repo / "aoe_sidecars" / f"episode_{episode_index:06d}_0_{length}.pt"
    if not all(path.is_file() for path in latent_paths) or not valid_aoe_sidecar(aoe_path):
        return False
    action_path = output_repo / str(info["data_path"]).format(
        episode_chunk=chunk,
        episode_index=episode_index,
    )
    if benchmark == "libero":
        return libero_action_parquet_is_native(action_path)
    return action_path.is_file()


# Input is an official LingBot repository name; output is its benchmark task name.
def robotwin_task_name(repo: Path) -> str:
    """Remove official collection suffixes without changing repository contents."""
    task_name = repo.name
    for suffix in ("-demo_", "-piper_", "-aloha-agilex_"):
        task_name = task_name.split(suffix, maxsplit=1)[0]
    return task_name


# Inputs are one official cache window and camera; output is a generated missing Wan VAE cache file.
@torch.no_grad()
def generate_missing_robotwin_latent(
    streaming_vae: StreamingVAE,
    source_repo: Path,
    info: dict[str, Any],
    episode_index: int,
    chunk: int,
    start: int,
    end: int,
    camera_key: str,
    reference: dict[str, Any],
    device: torch.device,
) -> Path:
    """Fill one absent official cache using the released base VAE and aligned sibling metadata."""
    camera_keys = preparation_profile("robotwin").camera_keys
    camera_index = camera_keys.index(camera_key)
    target_hw = (256, 320) if camera_index == 0 else (128, 160)
    frame_ids = [int(value) for value in reference["frame_ids"]]
    video_path = source_repo / str(info["video_path"]).format(
        episode_chunk=chunk,
        episode_index=episode_index,
        video_key=camera_key,
    )
    frames = load_resized_video_frames(video_path, frame_ids, target_hw)
    latent = encode_video_latent(streaming_vae, frames, device, torch.bfloat16)
    output_path = (
        source_repo
        / "latents"
        / f"chunk-{chunk:03d}"
        / camera_key
        / f"episode_{episode_index:06d}_{start}_{end}.pth"
    )
    payload = dict(reference)
    payload.update(
        {
            "latent": rearrange(latent, "f h w c -> (f h w) c"),
            "latent_num_frames": latent.shape[0],
            "latent_height": latent.shape[1],
            "latent_width": latent.shape[2],
            "video_num_frames": len(frame_ids),
            "video_height": target_hw[0],
            "video_width": target_hw[1],
            "start_frame": start,
            "end_frame": end,
        }
    )
    save_torch_atomic(payload, output_path)
    return output_path


# Inputs are official native data and geometry; output is a linked dataset with AoE-only sidecars.
def prepare_official_robotwin(
    source_root: Path,
    output_root: Path,
    trajectory_map: dict[tuple[str, int], Path],
    selected_tasks: set[str] | None,
    rank: int,
    world_size: int,
    local_rank: int,
    episodes_per_task: int,
    refresh_aoe_sidecars: bool,
    repair_missing_latents: bool,
    model_root: Path,
) -> None:
    """Preserve every existing native cache and fill release omissions with the base VAE."""
    repositories = [path.parent.parent for path in sorted(source_root.glob("lerobot_robotwin_eef_*/**/meta/info.json"))]
    repositories = [repo for repo in repositories if selected_tasks is None or robotwin_task_name(repo) in selected_tasks]
    repositories = [repo for index, repo in enumerate(repositories) if index % world_size == rank]
    prepared = 0
    repaired = 0
    streaming_vae: StreamingVAE | None = None
    device = torch.device(f"cuda:{local_rank}")
    camera_keys = preparation_profile("robotwin").camera_keys
    for source_repo in repositories:
        relative = source_repo.relative_to(source_root.resolve())
        output_repo = output_root / relative
        episodes = initialize_output_repo(source_repo, output_repo, link_data=True)
        if episodes_per_task > 0:
            episodes = episodes[:episodes_per_task]
            episodes_path = output_repo / "meta" / "episodes.jsonl"
            episodes_path.write_text(
                "".join(json.dumps(episode, ensure_ascii=False) + "\n" for episode in episodes),
                encoding="utf-8",
            )
            info_path = output_repo / "meta" / "info.json"
            smoke_info = json.loads(info_path.read_text(encoding="utf-8"))
            smoke_info["total_episodes"] = len(episodes)
            smoke_info["total_frames"] = sum(int(episode["length"]) for episode in episodes)
            info_path.write_text(json.dumps(smoke_info, indent=4), encoding="utf-8")
        if not (output_repo / "latents").exists():
            os.symlink((source_repo / "latents").resolve(), output_repo / "latents")
        info = json.loads((source_repo / "meta" / "info.json").read_text(encoding="utf-8"))
        if list(info["features"]["observation.state"]["shape"]) != [16] or list(
            info["features"]["action"]["shape"]
        ) != [16]:
            raise ValueError(f"not an official LingBot RoboTwin EEF repository: {source_repo}")
        for episode in episodes:
            episode_index = int(episode["episode_index"])
            chunk = episode_index // int(info["chunks_size"])
            geometry_key = (str(source_repo.resolve()), episode_index)
            if geometry_key not in trajectory_map:
                raise KeyError(f"missing official RoboTwin geometry for {geometry_key}")
            for window in episode["action_config"]:
                start = int(window["start_frame"])
                end = int(window["end_frame"])
                latent_paths = {
                    camera_key: source_repo
                    / "latents"
                    / f"chunk-{chunk:03d}"
                    / camera_key
                    / f"episode_{episode_index:06d}_{start}_{end}.pth"
                    for camera_key in camera_keys
                }
                missing_cameras = [camera_key for camera_key, path in latent_paths.items() if not path.is_file()]
                if missing_cameras:
                    if not repair_missing_latents:
                        raise FileNotFoundError(latent_paths[missing_cameras[0]])
                    reference_path = next((path for path in latent_paths.values() if path.is_file()), None)
                    if reference_path is None:
                        raise FileNotFoundError(f"all three camera latents are missing for {source_repo}:{episode_index}")
                    if streaming_vae is None:
                        vae = AutoencoderKLWan.from_pretrained(
                            str(model_root / "vae"), torch_dtype=torch.bfloat16
                        ).to(device).eval()
                        vae.requires_grad_(False)
                        streaming_vae = StreamingVAE(vae)
                    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
                    for camera_key in missing_cameras:
                        generated = generate_missing_robotwin_latent(
                            streaming_vae,
                            source_repo,
                            info,
                            episode_index,
                            chunk,
                            start,
                            end,
                            camera_key,
                            reference,
                            device,
                        )
                        repaired += 1
                        print(
                            json.dumps(
                                {
                                    "rank": rank,
                                    "stage": "repair_robotwin_latent",
                                    "generated": str(generated),
                                }
                            ),
                            flush=True,
                        )
                sidecar_path = output_repo / "aoe_sidecars" / f"episode_{episode_index:06d}_{start}_{end}.pt"
                if valid_aoe_sidecar(sidecar_path) and not refresh_aoe_sidecars:
                    prepared += 1
                    continue
                latent_path = latent_paths["observation.images.cam_high"]
                latent = torch.load(latent_path, map_location="cpu", weights_only=False)
                frame_ids = [int(value) for value in latent["frame_ids"]]
                video = source_repo / str(info["video_path"]).format(
                    episode_chunk=chunk,
                    episode_index=episode_index,
                    video_key="observation.images.cam_high",
                )
                frames = load_video_frames(video, frame_ids, (256, 320))
                save_torch_atomic(build_aoe_sidecar(trajectory_map[geometry_key], frame_ids, frames), sidecar_path)
                prepared += 1
    empty_embedding = source_root / "empty_emb.pt"
    if rank == 0 and not (output_root / "empty_emb.pt").exists():
        os.symlink(empty_embedding.resolve(), output_root / "empty_emb.pt")
    print(
        json.dumps(
            {
                "rank": rank,
                "world_size": world_size,
                "prepared_windows": prepared,
                "repaired_latents": repaired,
            }
        ),
        flush=True,
    )


# Input is CLI source/model/trajectory index; output is a fresh native LingBot latent dataset.
def main() -> None:
    """Encode every episode with benchmark-native frame_stride and action_per_frame."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("libero", "robotwin"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--trajectory-index", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--task-list", type=Path)
    parser.add_argument("--episodes-per-task", type=int, default=0)
    parser.add_argument("--refresh-aoe-sidecars", action="store_true")
    parser.add_argument("--repair-missing-latents", action="store_true")
    parser.add_argument("--reuse-prepared-root", type=Path)
    args = parser.parse_args()
    profile = preparation_profile(args.benchmark)
    frame_stride = profile.action_per_frame // 4
    rank = int(os.environ["RANK"]) if "RANK" in os.environ else 0
    world_size = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    local_rank = int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else 0
    with args.trajectory_index.open(encoding="utf-8") as handle:
        trajectory_rows = [json.loads(line) for line in handle if line.strip()]
    trajectory_map = {
        (str(Path(row["repo_root"]).resolve()), int(row["episode_index"])): Path(row["pose_sidecar_path"])
        for row in trajectory_rows
    }
    selected_tasks = None
    if args.task_list is not None:
        selected_tasks = {line.strip() for line in args.task_list.read_text(encoding="utf-8").splitlines() if line.strip()}
    if args.benchmark == "robotwin":
        prepare_official_robotwin(
            args.source_root.resolve(),
            args.output_root,
            trajectory_map,
            selected_tasks,
            rank,
            world_size,
            local_rank,
            args.episodes_per_task,
            args.refresh_aoe_sidecars,
            args.repair_missing_latents,
            args.model,
        )
        return
    if args.reuse_prepared_root is not None and args.refresh_aoe_sidecars:
        raise ValueError("cannot refresh AoE sidecars through an immutable prepared-cache link")
    device = torch.device(f"cuda:{local_rank}")
    streaming_vae: StreamingVAE | None = None
    tokenizer: T5TokenizerFast | None = None
    text_encoder: UMT5EncoderModel | None = None
    repo_paths = sorted(path.parent.parent for path in args.source_root.resolve().rglob("meta/info.json"))
    repo_paths = [path for index, path in enumerate(repo_paths) if index % world_size == rank]
    prepared = 0
    for source_repo in repo_paths:
        if selected_tasks is not None and source_repo.name not in selected_tasks:
            continue
        relative = source_repo.relative_to(args.source_root.resolve())
        output_repo = args.output_root / relative
        episodes = initialize_output_repo(source_repo, output_repo, link_data=False)
        if args.reuse_prepared_root is not None:
            cached_repo = args.reuse_prepared_root.resolve() / relative
            link_prepared_cache(cached_repo / "latents", output_repo / "latents")
            link_prepared_cache(cached_repo / "aoe_sidecars", output_repo / "aoe_sidecars")
        info = json.loads((output_repo / "meta" / "info.json").read_text(encoding="utf-8"))
        video_template = info["video_path"]
        camera_keys = list(profile.camera_keys)
        camera_mapping = camera_key_mapping(args.benchmark, camera_keys)
        output_episodes = []
        for episode in episodes:
            episode_index = int(episode["episode_index"])
            length = int(episode["length"])
            frame_ids = list(range(0, length, frame_stride))
            usable_count = ((len(frame_ids) - 1) // 4) * 4 + 1
            frame_ids = frame_ids[:usable_count]
            if len(frame_ids) < 5:
                raise ValueError(f"episode {source_repo}:{episode_index} is too short for one latent transition")
            action_config = {"start_frame": 0, "end_frame": length, "action_text": episode["tasks"][0]}
            episode["action_config"] = [action_config]
            chunk = episode_index // int(info["chunks_size"])
            source_action_path = source_repo / str(info["data_path"]).format(
                episode_chunk=chunk,
                episode_index=episode_index,
            )
            output_action_path = output_repo / str(info["data_path"]).format(
                episode_chunk=chunk,
                episode_index=episode_index,
            )
            convert_libero_action_parquet(source_action_path, output_action_path)
            if episode_is_prepared(
                output_repo,
                episode_index,
                length,
                chunk,
                camera_keys,
                args.benchmark,
                info,
                args.refresh_aoe_sidecars,
            ):
                output_episodes.append(episode)
                prepared += 1
                continue
            if args.reuse_prepared_root is not None:
                raise FileNotFoundError(
                    f"prepared cache is incomplete for {source_repo}:{episode_index}; "
                    "rerun without --reuse-prepared-root to regenerate it"
                )
            text_embedding: torch.Tensor | None = None
            external_frames: torch.Tensor | None = None
            for camera_index, (camera_key, source_camera_key) in enumerate(camera_mapping):
                video_path = source_repo / video_template.format(
                    episode_chunk=chunk, episode_index=episode_index, video_key=source_camera_key
                )
                if args.benchmark == "robotwin" and camera_index > 0:
                    target_hw = (profile.height // 2, profile.width // 2)
                else:
                    target_hw = (profile.height, profile.width)
                latent_dir = output_repo / "latents" / f"chunk-{chunk:03d}" / camera_key
                latent_dir.mkdir(parents=True, exist_ok=True)
                latent_path = latent_dir / f"episode_{episode_index:06d}_0_{length}.pth"
                if latent_path.is_file() and camera_index > 0:
                    continue
                frames = load_video_frames(video_path, frame_ids, target_hw)
                if camera_index == 0:
                    external_frames = frames
                if latent_path.is_file():
                    continue
                if streaming_vae is None:
                    vae = AutoencoderKLWan.from_pretrained(
                        str(args.model / "vae"), torch_dtype=torch.bfloat16
                    ).to(device).eval()
                    vae.requires_grad_(False)
                    streaming_vae = StreamingVAE(vae)
                if tokenizer is None or text_encoder is None:
                    tokenizer = T5TokenizerFast.from_pretrained(str(args.model / "tokenizer"))
                    text_encoder = UMT5EncoderModel.from_pretrained(
                        str(args.model / "text_encoder"), torch_dtype=torch.bfloat16
                    ).to(device).eval()
                    text_encoder.requires_grad_(False)
                if text_embedding is None:
                    text_embedding = encode_text(tokenizer, text_encoder, episode["tasks"][0], device)
                latent = encode_video_latent(streaming_vae, frames, device, torch.bfloat16)
                save_torch_atomic(
                    {
                        "latent": rearrange(latent, "f h w c -> (f h w) c"),
                        "latent_num_frames": latent.shape[0],
                        "latent_height": latent.shape[1],
                        "latent_width": latent.shape[2],
                        "video_num_frames": len(frame_ids),
                        "video_height": target_hw[0],
                        "video_width": target_hw[1],
                        "text_emb": text_embedding,
                        "text": episode["tasks"][0],
                        "frame_ids": frame_ids,
                        "start_frame": 0,
                        "end_frame": length,
                        "fps": int(info["fps"]) / frame_stride,
                        "ori_fps": int(info["fps"]),
                    },
                    latent_path,
                )
            if external_frames is None:
                raise RuntimeError("external camera was not encoded")
            raw_key = (str(source_repo.resolve()), episode_index)
            if raw_key not in trajectory_map:
                raise KeyError(f"missing pose sidecar for {raw_key}")
            raw_path = trajectory_map[raw_key]
            aoe_dir = output_repo / "aoe_sidecars"
            aoe_dir.mkdir(parents=True, exist_ok=True)
            save_torch_atomic(
                build_aoe_sidecar(raw_path, frame_ids, external_frames),
                aoe_dir / f"episode_{episode_index:06d}_0_{length}.pt",
            )
            output_episodes.append(episode)
            prepared += 1
            if prepared % 10 == 0:
                print(json.dumps({"rank": rank, "prepared_episodes": prepared, "repo": str(source_repo)}), flush=True)
        with (output_repo / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as handle:
            for episode in output_episodes:
                handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
        convert_libero_action_stats(output_repo)
        write_libero_action_schema(output_repo, output_episodes)
    if rank == 0:
        empty_path = args.output_root / "empty_emb.pt"
        if args.reuse_prepared_root is not None:
            source_empty = args.reuse_prepared_root.resolve() / "empty_emb.pt"
            if not source_empty.is_file():
                raise FileNotFoundError(source_empty)
            if not empty_path.exists():
                os.symlink(source_empty, empty_path)
        elif not empty_path.is_file():
            if tokenizer is None or text_encoder is None:
                tokenizer = T5TokenizerFast.from_pretrained(str(args.model / "tokenizer"))
                text_encoder = UMT5EncoderModel.from_pretrained(
                    str(args.model / "text_encoder"), torch_dtype=torch.bfloat16
                ).to(device).eval()
                text_encoder.requires_grad_(False)
            empty_embedding = encode_text(tokenizer, text_encoder, "", device)
            save_torch_atomic(empty_embedding, empty_path)
    print(json.dumps({"rank": rank, "world_size": world_size, "prepared_episodes": prepared, "frame_stride": frame_stride}))


if __name__ == "__main__":
    main()
