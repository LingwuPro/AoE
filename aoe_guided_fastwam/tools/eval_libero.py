"""Evaluate FastWAM with its native action path on LIBERO or LIBERO-Plus."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco as _mujoco  # noqa: F401
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import DictConfig, open_dict
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENDOR_ROOT = PROJECT_ROOT / "vendor"
LIBERO_EVAL_ROOT = VENDOR_ROOT / "experiments" / "libero"
for import_root in (PROJECT_ROOT / "src", VENDOR_ROOT, VENDOR_ROOT / "src", LIBERO_EVAL_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)

from experiments.libero.eval_libero_single import (
    _load_model_checkpoint,
    _mixed_precision_to_model_dtype,
    _resolve_dataset_stats_path,
    _resolve_eval_device,
    _validate_visualize_future_video_cfg,
    run_single_episode,
)
from experiments.libero.libero_utils import (
    LIBERO_ENV_RESOLUTION,
    save_prediction_video,
    save_rollout_video,
)
from fastwam.datasets.lerobot.processors.fastwam_processor import FastWAMProcessor
from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from fastwam.utils.pytorch_utils import set_global_seed
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

from aoe_guided_fastwam.libero_protocol import (
    ClassificationBundle,
    EvaluationProtocolError,
    TaskMetadata,
    add_protocol_arguments,
    create_evaluation_run,
    load_plus_task_metadata,
    load_resumable_task_result,
    resolve_evaluation_plan,
    resolve_prompt,
    resolve_worker_task_indices,
    task_result_path,
    validate_benchmark_shape,
    write_evaluation_summary,
    write_json_atomic,
)

SUITES = ("libero_10", "libero_goal", "libero_spatial", "libero_object")


# Input: benchmark order and protocol; output: original labels or validated Plus metadata.
def resolve_task_metadata(
    protocol: str,
    suite: str,
    task_names: Sequence[str],
    classification_path: str | None,
) -> tuple[tuple[TaskMetadata, ...], ClassificationBundle | None]:
    if protocol == "plus":
        path = (
            Path(classification_path)
            if classification_path is not None
            else Path(benchmark.__file__).resolve().with_name("task_classification.json")
        )
        classification = load_plus_task_metadata(path, suite, task_names)
        return classification.tasks, classification
    metadata = tuple(
        TaskMetadata(index + 1, task_name, "Original LIBERO", None) for index, task_name in enumerate(task_names)
    )
    return metadata, None


# Input: Hydra overrides; output: fully composed native FastWAM evaluation config.
def load_config(overrides: Sequence[str]) -> DictConfig:
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose(config_name="eval_libero", overrides=list(overrides))


# Input: native evaluation config; output: loaded FastWAM model and action processor.
def load_policy(cfg: DictConfig) -> tuple[torch.nn.Module, FastWAMProcessor, str, int, int, int]:
    if cfg.ckpt is None:
        raise ValueError("FastWAM checkpoint is required.")
    _validate_visualize_future_video_cfg(cfg)
    model_device = _resolve_eval_device(cfg)
    model_dtype = _mixed_precision_to_model_dtype(cfg.get("mixed_precision", "bf16"))
    model = instantiate(cfg.model, model_dtype=model_dtype, device=model_device)
    _load_model_checkpoint(model, str(cfg.ckpt))
    model = model.to(model_device).eval()
    stats_path = _resolve_dataset_stats_path(cfg)
    stats = load_dataset_stats_from_json(str(stats_path))
    processor: FastWAMProcessor = instantiate(cfg.data.train.processor).eval()
    processor.set_normalizer_from_stats(stats)
    action_horizon_value = cfg.EVALUATION.get("action_horizon")
    action_horizon = int(cfg.data.train.num_frames) - 1 if action_horizon_value is None else int(action_horizon_value)
    if action_horizon <= 0:
        raise ValueError(f"Action horizon must be positive, got {action_horizon}.")
    video_size = cfg.data.train.video_size
    if len(video_size) != 2:
        raise ValueError(f"data.train.video_size must be [H,W], got {video_size}.")
    return model, processor, model_device, action_horizon, int(video_size[1]), int(video_size[0])


# Input: trusted installed LIBERO task index; output: simulator initial states [N,S].
def load_initial_states(benchmark_instance: Any, task_index: int) -> Any:
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(variable)
    os.environ[variable] = "1"
    try:
        return benchmark_instance.get_task_init_states(task_index)
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous


# Input: benchmark task and runtime settings; output: native single LIBERO environment and task prompt.
def construct_environment(
    benchmark_instance: Any,
    task_index: int,
    resolution: int,
    seed: int | None,
) -> tuple[OffScreenRenderEnv, str]:
    task = benchmark_instance.get_task(task_index)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
    environment = OffScreenRenderEnv(
        bddl_file_name=str(benchmark_instance.get_task_bddl_file_path(task_index)),
        camera_heights=resolution,
        camera_widths=resolution,
    )
    environment.seed(seed)
    return environment, task.language


# Input: official predicted-video clips; output: saved native diagnostic videos.
def save_predicted_clips(
    clips: Sequence[dict[str, Any]],
    output_dir: Path,
    episode_label: str,
    success: bool,
    prompt: str,
) -> None:
    if not clips:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    all_ground_truth: list[Any] = []
    all_predictions: list[Any] = []
    for clip in clips:
        ground_truth = clip["gt_frames"]
        predictions = clip["pred_frames"]
        all_ground_truth.extend(ground_truth)
        all_predictions.extend(predictions)
        save_prediction_video(
            output_dir,
            ground_truth,
            predictions,
            episode_label,
            clip["replan_idx"],
            success,
            prompt,
        )
    save_prediction_video(
        output_dir,
        all_ground_truth,
        all_predictions,
        episode_label,
        "all",
        success,
        prompt,
    )


# Input: one task variant and trial; output: native FastWAM success, prompt, and video path.
def run_episode(
    *,
    cfg: DictConfig,
    benchmark_instance: Any,
    protocol: str,
    task_index: int,
    episode_index: int,
    model: torch.nn.Module,
    processor: FastWAMProcessor,
    model_device: str,
    action_horizon: int,
    input_width: int,
    input_height: int,
    video_dir: Path,
    predicted_video_dir: Path,
) -> tuple[bool, str, str]:
    environment, benchmark_prompt = construct_environment(
        benchmark_instance,
        task_index,
        LIBERO_ENV_RESOLUTION,
        cfg.get("seed"),
    )
    try:
        prompt = resolve_prompt(
            protocol,
            benchmark_prompt,
            getattr(environment, "language_instruction", None),
        )
        initial_states = load_initial_states(benchmark_instance, task_index)
        initial_state = initial_states[episode_index % len(initial_states)]
        success, replay_images, predicted_clips, _ = run_single_episode(
            env=environment,
            initial_state=initial_state,
            task_description=prompt,
            model=model,
            processor=processor,
            cfg=cfg,
            episode_idx=episode_index,
            action_horizon=action_horizon,
            input_w=input_width,
            input_h=input_height,
            model_device=model_device,
        )
    finally:
        environment.close()
    video_dir.mkdir(parents=True, exist_ok=True)
    episode_label = f"task{task_index}_trial{episode_index}"
    video_path = save_rollout_video(video_dir, replay_images, episode_label, success, prompt)
    if bool(cfg.EVALUATION.get("visualize_future_video", False)):
        save_predicted_clips(predicted_clips, predicted_video_dir, episode_label, success, prompt)
    return success, prompt, video_path


# Input: CLI and Hydra overrides; output: final protocol-aware suite summary.
def run_evaluation(args: argparse.Namespace, overrides: Sequence[str]) -> dict[str, Any]:
    cfg = load_config(overrides)
    with open_dict(cfg):
        cfg.ckpt = str(Path(args.checkpoint).resolve())
        cfg.gpu_id = args.gpu_id
        cfg.EVALUATION.device = f"cuda:{args.gpu_id}"
        cfg.EVALUATION.task_suite_name = args.libero_benchmark
        cfg.EVALUATION.num_trials = args.test_num or (50 if args.protocol == "original" else 1)
        if args.dataset_stats is not None:
            cfg.EVALUATION.dataset_stats_path = str(Path(args.dataset_stats).resolve())
    if cfg.get("seed") is not None:
        set_global_seed(int(cfg.seed), get_worker_init_fn=False)
    benchmark_instance = benchmark.get_benchmark_dict()[args.libero_benchmark]()
    total_tasks = int(benchmark_instance.get_num_tasks())
    validate_benchmark_shape(args.protocol, total_tasks, args.libero_benchmark)
    plan = resolve_evaluation_plan(args.protocol, total_tasks, args.task_range, args.test_num)
    worker_task_indices = resolve_worker_task_indices(plan, args.worker_index, args.worker_count)
    task_names = tuple(benchmark_instance.get_task(index).name for index in range(total_tasks))
    task_metadata, classification = resolve_task_metadata(
        args.protocol, args.libero_benchmark, task_names, args.task_classification
    )
    run = create_evaluation_run(
        framework="fastwam",
        output_root=args.out_dir,
        suite=args.libero_benchmark,
        plan=plan,
        checkpoint_id=args.checkpoint_id,
        task_names=task_names,
        task_metadata=task_metadata,
        evaluator_path=__file__,
        benchmark_module_path=benchmark.__file__,
        classification=classification,
        package_names=("libero", "robosuite", "mujoco", "numpy", "torch", "hydra-core"),
    )
    print(
        f"protocol={plan.protocol} suite={args.libero_benchmark} entries={plan.selected_task_count} "
        f"trials_per_entry={plan.trials_per_task} denominator={plan.denominator}"
    )
    print(
        f"worker={args.worker_index}/{args.worker_count} "
        f"task_range=[{worker_task_indices.start},{worker_task_indices.stop})"
    )
    print(f"manifest={run.manifest_path}")
    model: torch.nn.Module | None = None
    processor: FastWAMProcessor | None = None
    policy_runtime: tuple[str, int, int, int] | None = None
    expected_fields_by_task: dict[int, dict[str, Any]] = {}
    results_by_task: dict[int, dict[str, Any]] = {}
    for task_index in tqdm(plan.task_indices, total=plan.selected_task_count):
        metadata = task_metadata[task_index]
        result_path = task_result_path(run, plan.protocol, args.libero_benchmark, task_index)
        expected_fields = {
            "protocol": plan.protocol,
            "suite": args.libero_benchmark,
            "task_index": task_index,
            "task_id": metadata.task_id,
            "task_name": metadata.name,
            "category": metadata.category,
            "difficulty_level": metadata.difficulty_level,
        }
        expected_fields_by_task[task_index] = expected_fields
        result = load_resumable_task_result(
            result_path,
            run_fingerprint=run.run_fingerprint,
            manifest_reference=run.manifest_reference,
            manifest_sha256=run.manifest_sha256,
            expected_task_fields=expected_fields,
            trials_per_task=plan.trials_per_task,
        )
        if result is not None:
            completed_trials = int(result["denominator"])
            outcomes = list(result.get("episode_successes", []))
            video_paths = list(result.get("video_paths", []))
            if len(outcomes) != completed_trials or len(video_paths) != completed_trials:
                raise EvaluationProtocolError(f"Resumable result has incomplete episode records: {result_path}")
            results_by_task[task_index] = result
    summary = write_evaluation_summary(
        run,
        plan,
        args.libero_benchmark,
        [results_by_task[index] for index in sorted(results_by_task)],
    )
    if args.summary_only:
        print(f"summary={run.summary_path}")
        return summary
    for task_index in tqdm(worker_task_indices, total=len(worker_task_indices)):
        metadata = task_metadata[task_index]
        result_path = task_result_path(run, plan.protocol, args.libero_benchmark, task_index)
        expected_fields = expected_fields_by_task[task_index]
        result = results_by_task.get(task_index)
        if result is None:
            successes = 0
            completed_trials = 0
            outcomes = []
            video_paths = []
            prompt = None
        else:
            successes = int(result["successes"])
            completed_trials = int(result["denominator"])
            outcomes = list(result["episode_successes"])
            video_paths = list(result["video_paths"])
            prompt = str(result["prompt"])
        for episode_index in tqdm(
            range(completed_trials, plan.trials_per_task),
            total=plan.trials_per_task - completed_trials,
            leave=False,
        ):
            if model is None or processor is None or policy_runtime is None:
                model, processor, model_device, action_horizon, input_width, input_height = load_policy(cfg)
                policy_runtime = (model_device, action_horizon, input_width, input_height)
            model_device, action_horizon, input_width, input_height = policy_runtime
            video_dir = run.video_root if plan.protocol == "plus" else run.video_root / "videos"
            predicted_video_dir = (
                run.run_root / "predicted_videos" / args.libero_benchmark
                if plan.protocol == "plus"
                else run.video_root / "predicted_videos"
            )
            success, prompt, video_path = run_episode(
                cfg=cfg,
                benchmark_instance=benchmark_instance,
                protocol=plan.protocol,
                task_index=task_index,
                episode_index=episode_index,
                model=model,
                processor=processor,
                model_device=model_device,
                action_horizon=action_horizon,
                input_width=input_width,
                input_height=input_height,
                video_dir=video_dir,
                predicted_video_dir=predicted_video_dir,
            )
            successes += int(success)
            completed_trials = episode_index + 1
            outcomes.append(success)
            video_paths.append(video_path)
            success_rate = successes / completed_trials
            result = {
                "succ_num": float(successes),
                "total_num": float(completed_trials),
                "succ_rate": success_rate,
                **expected_fields,
                "prompt": prompt,
                "successes": successes,
                "denominator": completed_trials,
                "success_rate": success_rate,
                "episode_successes": outcomes,
                "video_paths": video_paths,
                "run_fingerprint": run.run_fingerprint,
                "provenance": {
                    "manifest": run.manifest_reference,
                    "manifest_sha256": run.manifest_sha256,
                },
            }
            write_json_atomic(result, result_path)
            results_by_task[task_index] = result
            summary = write_evaluation_summary(
                run,
                plan,
                args.libero_benchmark,
                [results_by_task[index] for index in sorted(results_by_task)],
            )
            print(f"task={task_index} success={successes}/{completed_trials} rate={success_rate:.4f}")
        if result is None:
            raise AssertionError("A validated evaluation plan produced no trials.")
        results_by_task[task_index] = result
        summary = write_evaluation_summary(
            run,
            plan,
            args.libero_benchmark,
            [results_by_task[index] for index in sorted(results_by_task)],
        )
        completed = summary["completed"]
        print(
            f"observed={completed['successes']}/{completed['denominator']} "
            f"rate={completed['observed_success_rate']:.4f} reportable={summary['score']['reportable']}"
        )
    print(f"summary={run.summary_path}")
    return summary


# Input: process argv; output: parsed protocol args and native Hydra overrides.
def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-id", default=None)
    parser.add_argument("--dataset-stats", default=None)
    parser.add_argument("--libero-benchmark", choices=SUITES, default="libero_10")
    parser.add_argument("--out-dir", default="work_dirs/eval_libero")
    parser.add_argument("--task-classification", default=None)
    parser.add_argument("--gpu-id", type=int, default=0)
    add_protocol_arguments(parser)
    args, overrides = parser.parse_known_args()
    invalid = [value for value in overrides if "=" not in value]
    if invalid:
        parser.error(f"Unknown arguments must be Hydra key=value overrides: {invalid}")
    return args, overrides


# Input: process argv; output: completed evaluation or protocol error.
def main() -> None:
    args, overrides = parse_args()
    try:
        run_evaluation(args, overrides)
    except EvaluationProtocolError as exc:
        raise SystemExit(f"Evaluation protocol error: {exc}") from exc


if __name__ == "__main__":
    main()
