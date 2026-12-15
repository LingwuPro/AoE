"""Evaluate a native LingBot policy under original LIBERO or LIBERO-Plus."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import mujoco as _mujoco  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from tqdm import tqdm

from aoe_guided_lingbot.libero_protocol import (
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
from aoe_guided_lingbot.websocket_policy import WebsocketClientPolicy

SUITES = ("libero_10", "libero_goal", "libero_spatial", "libero_object")
CAMERA_KEYS = ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb")
LIBERO_RENDER_SIZE = 256
LINGBOT_INPUT_SIZE = 128
LIBERO_OPEN_GRIPPER = -1.0


# Input: camera dictionaries [T,H,W,3]; output: one side-by-side MP4.
def save_video(observations: Sequence[dict[str, np.ndarray]], output_path: Path, fps: int = 60) -> None:
    if not observations:
        print(f"No rollout frames for {output_path}; video skipped.")
        return
    base_height, base_width = observations[0][CAMERA_KEYS[0]].shape[:2]
    target_size = (base_width, base_height)
    frames = [
        np.hstack([cv2.resize(observation[key], target_size) for key in CAMERA_KEYS]).astype(np.uint8)
        for observation in observations
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, frames, fps=fps)


# Inputs are LIBERO environment arguments and seed; output is a seeded environment.
def construct_environment(env_args: dict[str, Any], seed: int) -> OffScreenRenderEnv:
    environment = OffScreenRenderEnv(**env_args)
    environment.seed(seed)
    return environment


# Input is raw RGB [256,256,3]; output matches the training RGB tensor [128,128,3].
def preprocess_camera_image(image: np.ndarray) -> np.ndarray:
    """Apply the IPEC LIBERO 180-degree rotation and training-time bilinear resize."""
    rotated = np.ascontiguousarray(image[::-1, ::-1])
    tensor = torch.from_numpy(rotated).permute(2, 0, 1).unsqueeze(0).float()
    resized = F.interpolate(
        tensor,
        size=(LINGBOT_INPUT_SIZE, LINGBOT_INPUT_SIZE),
        mode="bilinear",
        align_corners=False,
    )
    return resized.clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).numpy()


# Input: raw LIBERO observation [H,W,3]; output: native LingBot two-camera observation.
def extract_observation(observation: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        CAMERA_KEYS[0]: preprocess_camera_image(observation["agentview_image"]),
        CAMERA_KEYS[1]: preprocess_camera_image(observation["robot0_eye_in_hand_image"]),
    }


# Inputs are environment, simulator state, and wait count; output is the stabilized observation.
def initialize_environment(
    environment: OffScreenRenderEnv,
    initial_state: np.ndarray,
    num_steps_wait: int,
) -> dict[str, np.ndarray]:
    environment.reset()
    environment.set_init_state(initial_state)
    observation: dict[str, Any] | None = None
    dummy_action = [0.0] * 6 + [LIBERO_OPEN_GRIPPER]
    for _ in range(num_steps_wait):
        observation, _, _, _ = environment.step(dummy_action)
    if observation is None:
        raise RuntimeError("LIBERO initialization produced no observation.")
    return extract_observation(observation)


# Input: environment and one native 7D action; output: next camera observation and success flag.
def step_environment(environment: OffScreenRenderEnv, action: np.ndarray) -> tuple[dict[str, np.ndarray], bool]:
    observation, _, done, _ = environment.step(action)
    return extract_observation(observation), bool(done)


# Input: trusted installed LIBERO task index; output: simulator initial states [N,S].
def load_initial_states(benchmark_instance: Any, task_index: int) -> np.ndarray:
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


# Input: task metadata; output: filesystem-safe artifact label.
def artifact_label(protocol: str, metadata: TaskMetadata, prompt: str) -> str:
    source = metadata.name if protocol == "plus" else prompt
    return source.replace("/", "_").replace(" ", "_")


# Input: one benchmark entry and trial; output: native LingBot rollout success, prompt, and video path.
def run_episode(
    model: WebsocketClientPolicy,
    benchmark_instance: Any,
    protocol: str,
    task_index: int,
    metadata: TaskMetadata,
    video_root: Path,
    episode_index: int,
    seed: int,
    num_steps_wait: int,
) -> tuple[bool, str, str | None]:
    task = benchmark_instance.get_task(task_index)
    environment = construct_environment(
        {
            "bddl_file_name": benchmark_instance.get_task_bddl_file_path(task_index),
            "camera_heights": LIBERO_RENDER_SIZE,
            "camera_widths": LIBERO_RENDER_SIZE,
        },
        seed,
    )
    rollout_observations: list[dict[str, np.ndarray]] = []
    done = False
    try:
        prompt = resolve_prompt(
            protocol,
            benchmark_prompt=task.language,
            environment_prompt=getattr(environment, "language_instruction", None),
        )
        initial_states = load_initial_states(benchmark_instance, task_index)
        first_observation = initialize_environment(
            environment,
            initial_states[episode_index % initial_states.shape[0]],
            num_steps_wait,
        )
        model.infer({"reset": True, "prompt": prompt})
        first_chunk = True
        while environment.env.timestep < 800:
            prediction = model.infer({"obs": first_observation, "prompt": prompt})
            action = prediction["action"]
            if action.ndim != 3 or action.shape[0] != 7 or action.shape[2] % 4 != 0:
                raise ValueError(f"Expected native LingBot action [D,F,A] with D=7 and A divisible by 4, got {action.shape}.")
            actions_per_frame = action.shape[2] // 4
            key_frames: list[dict[str, np.ndarray]] = []
            start_frame = 1 if first_chunk else 0
            for frame_index in range(start_frame, action.shape[1]):
                for action_index in range(action.shape[2]):
                    observation, done = step_environment(environment, action[:, frame_index, action_index])
                    if done:
                        break
                    if (action_index + 1) % actions_per_frame == 0:
                        rollout_observations.append(observation)
                        key_frames.append(observation)
                if done:
                    break
            first_chunk = False
            if done:
                break
            model.infer(
                {
                    "obs": key_frames,
                    "compute_kv_cache": True,
                    "imagine": False,
                    "state": action,
                }
            )
    finally:
        environment.close()
    video_path = (
        video_root / f"{task_index}_{artifact_label(protocol, metadata, prompt)}" / f"{episode_index}_{done}.mp4"
    )
    save_video(rollout_observations, video_path)
    return done, prompt, str(video_path) if rollout_observations else None


# Input: one episode request; output: one atomic result after the rollout and video finish.
def run_episode_child(request_path: Path, result_path: Path) -> None:
    request = json.loads(request_path.read_text())
    np.random.seed(request["seed"])
    benchmark_instance = benchmark.get_benchmark_dict()[request["suite"]]()
    model = WebsocketClientPolicy(host=request["host"], port=request["port"])
    succeeded, prompt, video_path = run_episode(
        model,
        benchmark_instance,
        request["protocol"],
        request["task_index"],
        TaskMetadata(**request["metadata"]),
        Path(request["video_root"]),
        request["episode_index"],
        request["seed"],
        request["num_steps_wait"],
    )
    write_json_atomic({"succeeded": succeeded, "prompt": prompt, "video_path": video_path}, result_path)


# Input: child process group; output: terminated child and its encoder subprocesses.
def stop_episode_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


# Input: one planned episode; output: its completed result, with a fresh process per attempt.
def run_isolated_episode(
    args: argparse.Namespace,
    task_index: int,
    metadata: TaskMetadata,
    video_root: Path,
    episode_index: int,
) -> tuple[bool, str, str | None]:
    log_root = Path(args.out_dir) / "logs" / "episodes" / args.libero_benchmark
    log_root.mkdir(parents=True, exist_ok=True)
    episode_root = Path(tempfile.mkdtemp(prefix=f"task{task_index}_episode{episode_index}_", dir=log_root))
    request_path = episode_root / "request.json"
    write_json_atomic(
        {
            "suite": args.libero_benchmark,
            "host": args.host,
            "port": args.port,
            "protocol": args.protocol,
            "task_index": task_index,
            "metadata": asdict(metadata),
            "video_root": str(video_root),
            "episode_index": episode_index,
            "seed": args.seed,
            "num_steps_wait": args.num_steps_wait,
        },
        request_path,
    )
    for attempt in range(args.episode_max_retries + 1):
        result_path = episode_root / f"attempt{attempt}.json"
        log_path = episode_root / f"attempt{attempt}.log"
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--episode-request", str(request_path), "--episode-result", str(result_path),
        ]
        with log_path.open("w") as log_file:
            process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"episode task={task_index} trial={episode_index} attempt={attempt} pid={process.pid} log={log_path}", flush=True)
            try:
                try:
                    status = process.wait(timeout=args.episode_timeout)
                except subprocess.TimeoutExpired:
                    status = 124
            finally:
                stop_episode_process(process)
        if status == 0:
            result = json.loads(result_path.read_text())
            if type(result["succeeded"]) is not bool or not isinstance(result["prompt"], str):
                raise EvaluationProtocolError(f"Invalid episode result: {result_path}")
            if result["video_path"] is not None and not isinstance(result["video_path"], str):
                raise EvaluationProtocolError(f"Invalid episode video path: {result_path}")
            return result["succeeded"], result["prompt"], result["video_path"]
        print(f"episode task={task_index} trial={episode_index} exited={status}; log={log_path}", flush=True)
        if status in (2, 130, 143, -signal.SIGINT, -signal.SIGTERM) or attempt == args.episode_max_retries:
            raise EvaluationProtocolError(
                f"Episode task={task_index} trial={episode_index} did not complete (exit={status}); "
                f"no success/failure result recorded. See {log_path}"
            )
        time.sleep(args.episode_retry_delay)
    raise AssertionError("Episode retry loop produced no result")


# Input: benchmark order and protocol; output: original labels or validated Plus classification.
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


# Input: CLI evaluation selection; output: final suite summary.
def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint_id = args.checkpoint_id
    np.random.seed(args.seed)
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
        framework="lingbot-va",
        output_root=args.out_dir,
        suite=args.libero_benchmark,
        plan=plan,
        checkpoint_id=checkpoint_id,
        task_names=task_names,
        task_metadata=task_metadata,
        evaluator_path=__file__,
        benchmark_module_path=benchmark.__file__,
        classification=classification,
        package_names=("libero", "robosuite", "mujoco", "numpy", "torch", "websockets"),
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
            succeeded, prompt, video_path = run_isolated_episode(
                args,
                task_index,
                metadata,
                run.video_root,
                episode_index,
            )
            successes += int(succeeded)
            completed_trials = episode_index + 1
            outcomes.append(succeeded)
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


# Input: process argv; output: parsed LingBot evaluator arguments.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--libero-benchmark", choices=SUITES, default="libero_10")
    add_protocol_arguments(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=23908)
    parser.add_argument("--out-dir", default="outputs/libero")
    parser.add_argument("--task-classification", default=None)
    parser.add_argument("--checkpoint-id", default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-steps-wait", type=int, default=10)
    parser.add_argument("--episode-max-retries", type=int, default=5)
    parser.add_argument("--episode-retry-delay", type=float, default=5)
    parser.add_argument("--episode-timeout", type=float, default=7200)
    parser.add_argument("--episode-request", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--episode-result", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


# Input: termination signal and stack frame; output: exit that runs child cleanup.
def handle_termination(signum: int, _frame: Any) -> None:
    raise SystemExit(128 + signum)


# Input: process argv; output: completed evaluation or parser error.
def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, handle_termination)
    if args.episode_request is not None:
        if args.episode_result is None:
            parser.error("--episode-result is required with --episode-request")
        run_episode_child(args.episode_request, args.episode_result)
        return
    if args.episode_max_retries < 0 or args.episode_retry_delay < 0 or args.episode_timeout <= 0:
        parser.error("Episode retries/delay must be nonnegative and timeout must be positive")
    try:
        run_evaluation(args)
    except EvaluationProtocolError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
