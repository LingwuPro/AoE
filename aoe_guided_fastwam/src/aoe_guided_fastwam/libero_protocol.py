"""Protocol planning and result lifecycle helpers for LIBERO evaluation."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import secrets
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROTOCOLS = ("original", "plus")
ORIGINAL_SUITE_TASK_COUNT = 10
LIBERO_PLUS_SUITE_TASK_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}
LIBERO_PLUS_CLASSIFICATION_SEMANTIC_SHA256 = "84b63b9d836146286d62f6d2aafea15a8a68fd197bec1cba36930f22da9143ce"


class EvaluationProtocolError(ValueError):
    """Raised when an evaluation request violates a protocol invariant."""


@dataclass(frozen=True)
class EvaluationPlan:
    """Resolved task and trial selection."""

    protocol: str
    benchmark_total_tasks: int
    task_start: int
    task_end: int
    trials_per_task: int

    # Input: one plan; output: selected entry count.
    @property
    def selected_task_count(self) -> int:
        return self.task_end - self.task_start

    # Input: one plan; output: planned rollout denominator.
    @property
    def denominator(self) -> int:
        return self.selected_task_count * self.trials_per_task

    # Input: one plan; output: protocol-specific entry name.
    @property
    def selection_unit(self) -> str:
        return "task" if self.protocol == "original" else "variant"

    # Input: one plan; output: half-open selected indices.
    @property
    def task_indices(self) -> range:
        return range(self.task_start, self.task_end)

    # Input: one plan; output: JSON-serializable protocol description.
    def to_dict(self) -> dict[str, Any]:
        result = {
            "protocol": self.protocol,
            "benchmark_total_tasks": self.benchmark_total_tasks,
            "task_range": [self.task_start, self.task_end],
            "selection_unit": self.selection_unit,
            "selected_entries": self.selected_task_count,
            "trials_per_entry": self.trials_per_task,
            "denominator": self.denominator,
        }
        result[f"selected_{self.selection_unit}s"] = self.selected_task_count
        result[f"trials_per_{self.selection_unit}"] = self.trials_per_task
        return result


@dataclass(frozen=True)
class TaskMetadata:
    """Stable task metadata written beside each result."""

    task_id: int
    name: str
    category: str
    difficulty_level: int | None


@dataclass(frozen=True)
class ClassificationBundle:
    """Validated LIBERO-Plus classification and provenance."""

    tasks: tuple[TaskMetadata, ...]
    source: str
    sha256: str
    semantic_sha256: str


@dataclass(frozen=True)
class EvaluationRun:
    """Immutable paths and identifiers for one evaluation selection."""

    output_root: Path
    run_root: Path
    video_root: Path
    manifest_path: Path
    summary_path: Path
    manifest_reference: str
    manifest_sha256: str
    run_fingerprint: str
    manifest: dict[str, Any]


# Input: argparse parser; output: parser extended with shared protocol arguments.
def add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--protocol", choices=PROTOCOLS, default="original")
    parser.add_argument(
        "--task-range",
        type=int,
        nargs=2,
        default=None,
        metavar=("START", "END"),
        help="Optional half-open task or variant slice [START, END).",
    )
    parser.add_argument(
        "--test-num",
        type=int,
        default=None,
        help="Trials per entry: original defaults to 50 and Plus requires 1.",
    )
    parser.add_argument(
        "--worker-index",
        type=int,
        default=0,
        help="Zero-based worker shard within the selected evaluation plan.",
    )
    parser.add_argument(
        "--worker-count",
        type=int,
        default=1,
        help="Number of disjoint worker shards sharing the selected evaluation plan.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Validate existing task results and rebuild the summary without loading a policy.",
    )


# Input: protocol and optional identifier; output: normalized checkpoint identifier.
def normalize_checkpoint_id(protocol: str, checkpoint_id: str | None) -> str | None:
    if protocol not in PROTOCOLS:
        raise EvaluationProtocolError(f"Unknown protocol {protocol!r}; expected one of {PROTOCOLS}.")
    if checkpoint_id is None:
        if protocol == "plus":
            raise EvaluationProtocolError("LIBERO-Plus requires --checkpoint-id NAME@REVISION.")
        return None
    if not checkpoint_id.strip():
        raise EvaluationProtocolError("--checkpoint-id must be non-empty when provided.")
    return checkpoint_id.strip()


# Input: raw selection values; output: validated evaluation plan.
def resolve_evaluation_plan(
    protocol: str,
    benchmark_total_tasks: int,
    task_range: Sequence[int] | None = None,
    test_num: int | None = None,
) -> EvaluationPlan:
    if protocol not in PROTOCOLS:
        raise EvaluationProtocolError(f"Unknown protocol {protocol!r}; expected one of {PROTOCOLS}.")
    if benchmark_total_tasks <= 0:
        raise EvaluationProtocolError(f"Benchmark must contain tasks, got {benchmark_total_tasks}.")
    trials_per_task = (50 if protocol == "original" else 1) if test_num is None else test_num
    if trials_per_task <= 0:
        raise EvaluationProtocolError(f"--test-num must be positive, got {trials_per_task}.")
    if protocol == "plus" and trials_per_task != 1:
        raise EvaluationProtocolError("LIBERO-Plus requires exactly one trial per variant.")
    if task_range is None:
        task_start, task_end = 0, benchmark_total_tasks
    else:
        if len(task_range) != 2:
            raise EvaluationProtocolError("--task-range must be START END.")
        task_start, task_end = task_range
    if task_start < 0 or task_start >= task_end or task_end > benchmark_total_tasks:
        raise EvaluationProtocolError(
            f"Invalid --task-range [{task_start}, {task_end}) for {benchmark_total_tasks} benchmark entries."
        )
    return EvaluationPlan(protocol, benchmark_total_tasks, task_start, task_end, trials_per_task)


# Input: one evaluation plan and worker coordinates; output: disjoint task indices assigned to the worker.
def resolve_worker_task_indices(plan: EvaluationPlan, worker_index: int, worker_count: int) -> range:
    if worker_count <= 0:
        raise EvaluationProtocolError(f"--worker-count must be positive, got {worker_count}.")
    if worker_index < 0 or worker_index >= worker_count:
        raise EvaluationProtocolError(
            f"--worker-index must satisfy 0 <= index < {worker_count}, got {worker_index}."
        )
    start = plan.task_start + plan.selected_task_count * worker_index // worker_count
    end = plan.task_start + plan.selected_task_count * (worker_index + 1) // worker_count
    if start >= end:
        raise EvaluationProtocolError(
            f"Worker shard {worker_index}/{worker_count} is empty for {plan.selected_task_count} selected entries."
        )
    return range(start, end)


# Input: installed benchmark shape; output: None after exact protocol validation.
def validate_benchmark_shape(protocol: str, benchmark_total_tasks: int, suite: str) -> None:
    if protocol == "original" and benchmark_total_tasks != ORIGINAL_SUITE_TASK_COUNT:
        raise EvaluationProtocolError(f"Original LIBERO {suite} must expose 10 tasks, got {benchmark_total_tasks}.")
    if protocol == "plus":
        expected_count = LIBERO_PLUS_SUITE_TASK_COUNTS.get(suite)
        if expected_count is None:
            raise EvaluationProtocolError(f"No official LIBERO-Plus count is registered for {suite!r}.")
        if benchmark_total_tasks != expected_count:
            raise EvaluationProtocolError(
                f"Official LIBERO-Plus {suite} contains {expected_count} variants, got {benchmark_total_tasks}."
            )


# Input: filesystem path; output: SHA-256 content digest.
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Input: JSON-compatible payload; output: semantic SHA-256 digest.
def canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# Input: classification file and benchmark order; output: exactly aligned Plus metadata.
def load_plus_task_metadata(
    classification_path: str | Path,
    suite: str,
    task_names: Sequence[str],
    expected_semantic_sha256: str | None = LIBERO_PLUS_CLASSIFICATION_SEMANTIC_SHA256,
) -> ClassificationBundle:
    path = Path(classification_path).resolve()
    if not path.is_file():
        raise EvaluationProtocolError(f"LIBERO-Plus classification file is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationProtocolError(f"Could not read classification file {path}: {exc}") from exc
    semantic_sha256 = canonical_json_sha256(payload)
    if expected_semantic_sha256 is not None and semantic_sha256 != expected_semantic_sha256:
        raise EvaluationProtocolError(
            "LIBERO-Plus classification does not match the pinned official metadata: "
            f"expected {expected_semantic_sha256}, got {semantic_sha256}."
        )
    if not isinstance(payload, dict) or suite not in payload:
        raise EvaluationProtocolError(f"Classification file has no {suite!r} entry.")
    raw_tasks = payload[suite]
    if not isinstance(raw_tasks, list) or len(raw_tasks) != len(task_names):
        raw_count = len(raw_tasks) if isinstance(raw_tasks, list) else "non-list"
        raise EvaluationProtocolError(
            f"Classification/benchmark size mismatch for {suite}: {raw_count} versus {len(task_names)}."
        )
    tasks: list[TaskMetadata] = []
    for task_index, (raw_task, benchmark_name) in enumerate(zip(raw_tasks, task_names, strict=True)):
        if not isinstance(raw_task, dict):
            raise EvaluationProtocolError(f"Classification entry {task_index} is not an object.")
        task_id = raw_task.get("id")
        name = raw_task.get("name")
        category = raw_task.get("category")
        difficulty = raw_task.get("difficulty_level")
        if task_id != task_index + 1:
            raise EvaluationProtocolError(f"Classification entry {task_index} has invalid id {task_id!r}.")
        if name != benchmark_name:
            raise EvaluationProtocolError(
                f"Classification order mismatch at {task_index}: metadata={name!r}, benchmark={benchmark_name!r}."
            )
        if not isinstance(category, str) or not category.strip():
            raise EvaluationProtocolError(f"Classification entry {task_index} has no category.")
        if difficulty is not None and (not isinstance(difficulty, int) or isinstance(difficulty, bool)):
            raise EvaluationProtocolError(f"Classification entry {task_index} has invalid difficulty {difficulty!r}.")
        tasks.append(TaskMetadata(task_id, name, category, difficulty))
    return ClassificationBundle(tuple(tasks), str(path), sha256_file(path), semantic_sha256)


# Input: protocol and two prompt sources; output: instruction used by the policy.
def resolve_prompt(protocol: str, benchmark_prompt: str, environment_prompt: str | None) -> str:
    if protocol == "original":
        return benchmark_prompt
    if not isinstance(environment_prompt, str) or not environment_prompt.strip():
        raise EvaluationProtocolError("LIBERO-Plus environment has no non-empty BDDL language instruction.")
    return environment_prompt.strip()


# Input: optional difficulty level; output: stable aggregation key.
def difficulty_key(level: int | None) -> str:
    return "Unclassified" if level is None else str(level)


# Input: plan and metadata; output: planned category and difficulty denominators.
def planned_breakdown(plan: EvaluationPlan, task_metadata: Sequence[TaskMetadata]) -> dict[str, Any]:
    selected = [task_metadata[index] for index in plan.task_indices]
    categories = Counter(item.category for item in selected)
    difficulties = Counter(difficulty_key(item.difficulty_level) for item in selected)

    def build(counts: Counter[str]) -> dict[str, dict[str, int]]:
        return {
            key: {
                "entries": count,
                f"{plan.selection_unit}s": count,
                "denominator": count * plan.trials_per_task,
            }
            for key, count in sorted(counts.items())
        }

    return {"by_category": build(categories), "by_difficulty": build(difficulties)}


# Input: completed task result objects; output: observed global/category/difficulty rates.
def aggregate_task_results(
    task_results: Iterable[Mapping[str, Any]], selection_unit: str = "variant"
) -> dict[str, Any]:
    if selection_unit not in {"task", "variant"}:
        raise EvaluationProtocolError(f"Unknown selection unit {selection_unit!r}.")
    totals = {"completed_entries": 0, "successes": 0, "denominator": 0}
    by_category: dict[str, dict[str, int]] = {}
    by_difficulty: dict[str, dict[str, int]] = {}
    for result in task_results:
        successes = result.get("successes")
        denominator = result.get("denominator")
        if (
            not isinstance(successes, int)
            or isinstance(successes, bool)
            or not isinstance(denominator, int)
            or isinstance(denominator, bool)
            or denominator <= 0
            or successes < 0
            or successes > denominator
        ):
            raise EvaluationProtocolError("Each result must satisfy integer 0 <= successes <= denominator.")
        category = result.get("category")
        if not isinstance(category, str) or not category:
            category = "Unclassified"
        difficulty = result.get("difficulty_level")
        difficulty_name = difficulty_key(difficulty if isinstance(difficulty, int) else None)
        for groups, key in ((by_category, category), (by_difficulty, difficulty_name)):
            group = groups.setdefault(key, {"completed_entries": 0, "successes": 0, "denominator": 0})
            group["completed_entries"] += 1
            group["successes"] += successes
            group["denominator"] += denominator
        totals["completed_entries"] += 1
        totals["successes"] += successes
        totals["denominator"] += denominator

    def finish(groups: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, int | float]]:
        return {
            key: {
                **group,
                f"completed_{selection_unit}s": group["completed_entries"],
                "observed_success_rate": group["successes"] / group["denominator"],
            }
            for key, group in sorted(groups.items())
        }

    denominator = totals["denominator"]
    return {
        **totals,
        f"completed_{selection_unit}s": totals["completed_entries"],
        "observed_success_rate": totals["successes"] / denominator if denominator else None,
        "by_category": finish(by_category),
        "by_difficulty": finish(by_difficulty),
    }


# Input: plan and completed totals; output: reportability status and coverage.
def describe_evaluation_status(plan: EvaluationPlan, completed: Mapping[str, Any]) -> dict[str, Any]:
    completed_entries = completed.get("completed_entries")
    completed_denominator = completed.get("denominator")
    if (
        not isinstance(completed_entries, int)
        or not isinstance(completed_denominator, int)
        or completed_entries < 0
        or completed_entries > plan.selected_task_count
        or completed_denominator < 0
        or completed_denominator > plan.denominator
    ):
        raise EvaluationProtocolError("Completed results exceed the selected evaluation plan.")
    is_full_suite = plan.task_start == 0 and plan.task_end == plan.benchmark_total_tasks
    is_plan_complete = completed_entries == plan.selected_task_count and completed_denominator == plan.denominator
    canonical_trials = 50 if plan.protocol == "original" else 1
    canonical_count = plan.trials_per_task == canonical_trials
    reportable = is_full_suite and is_plan_complete and canonical_count
    if reportable:
        status, reason = "complete", "complete_full_suite"
    elif is_full_suite and is_plan_complete:
        status, reason = "complete_noncanonical", "noncanonical_trial_count"
    elif is_plan_complete:
        status, reason = "complete_shard", "intentional_shard"
    else:
        status, reason = "in_progress", "incomplete_run"
    official_denominator = plan.benchmark_total_tasks * canonical_trials
    return {
        "status": status,
        "scope": "full_suite" if is_full_suite else "shard",
        "is_plan_complete": is_plan_complete,
        "is_full_suite": is_full_suite,
        "uses_canonical_trial_count": canonical_count,
        "canonical_trials_per_entry": canonical_trials,
        "reportable_as_full_suite_score": reportable,
        "score_reason": reason,
        "official_full_suite_denominator": official_denominator,
        "planned_coverage_fraction": plan.denominator / official_denominator,
        "completed_coverage_fraction": completed_denominator / official_denominator,
    }


# Input: JSON path; output: validated object payload.
def read_json_object(path: str | Path) -> dict[str, Any]:
    input_path = Path(path)
    try:
        payload = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationProtocolError(f"Could not read JSON file {input_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvaluationProtocolError(f"JSON file {input_path} must contain an object.")
    return payload


# Input: JSON payload and target path; output: atomically replaced file.
def write_json_atomic(payload: Mapping[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent, text=True
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as file_obj:
            file_obj.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


# Input: immutable manifest payload; output: created or exactly matched manifest.
def load_or_create_manifest(payload: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    output_path = Path(path)
    expected = dict(payload)
    if output_path.exists():
        existing = read_json_object(output_path)
        stable_existing = {key: value for key, value in existing.items() if key != "created_at_utc"}
        stable_expected = {key: value for key, value in expected.items() if key != "created_at_utc"}
        if stable_existing != stable_expected:
            raise EvaluationProtocolError(f"Existing manifest {output_path} does not match this run.")
        return existing
    write_json_atomic(expected, output_path)
    return expected


# Input: result path and expected run/task fields; output: resumable partial result or None.
def load_resumable_task_result(
    path: str | Path,
    *,
    run_fingerprint: str,
    manifest_reference: str,
    manifest_sha256: str,
    expected_task_fields: Mapping[str, Any],
    trials_per_task: int,
) -> dict[str, Any] | None:
    input_path = Path(path)
    if not input_path.is_file():
        return None
    result = read_json_object(input_path)
    if result.get("run_fingerprint") != run_fingerprint:
        return None
    for field, expected in expected_task_fields.items():
        if result.get(field) != expected:
            raise EvaluationProtocolError(
                f"Resumable result {input_path} has {field}={result.get(field)!r}; expected {expected!r}."
            )
    provenance = result.get("provenance")
    if not isinstance(provenance, dict):
        raise EvaluationProtocolError(f"Resumable result {input_path} has no provenance object.")
    if provenance.get("manifest") != manifest_reference or provenance.get("manifest_sha256") != manifest_sha256:
        raise EvaluationProtocolError(f"Resumable result {input_path} does not reference this run manifest.")
    successes = result.get("successes")
    denominator = result.get("denominator")
    if (
        not isinstance(successes, int)
        or isinstance(successes, bool)
        or not isinstance(denominator, int)
        or isinstance(denominator, bool)
        or denominator <= 0
        or denominator > trials_per_task
        or successes < 0
        or successes > denominator
    ):
        raise EvaluationProtocolError(f"Resumable result {input_path} has invalid totals.")
    rate = result.get("success_rate")
    if not isinstance(rate, (int, float)) or isinstance(rate, bool) or abs(rate - successes / denominator) > 1e-12:
        raise EvaluationProtocolError(f"Resumable result {input_path} has an inconsistent success rate.")
    prompt = result.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise EvaluationProtocolError(f"Resumable result {input_path} has no prompt.")
    return result


# Input: distribution names; output: installed package versions or null values.
def installed_versions(names: Sequence[str]) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


# Input: protocol runtime inputs; output: immutable run layout and manifest.
def create_evaluation_run(
    *,
    framework: str,
    output_root: str | Path,
    suite: str,
    plan: EvaluationPlan,
    checkpoint_id: str | None,
    task_names: Sequence[str],
    task_metadata: Sequence[TaskMetadata],
    evaluator_path: str | Path,
    benchmark_module_path: str | Path,
    classification: ClassificationBundle | None,
    package_names: Sequence[str],
) -> EvaluationRun:
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    evaluator = Path(evaluator_path).resolve()
    protocol_path = Path(__file__).resolve()
    benchmark_path = Path(benchmark_module_path).resolve()
    normalized_checkpoint_id = normalize_checkpoint_id(plan.protocol, checkpoint_id)
    run_identity = {
        "schema_version": 1,
        "framework": framework,
        "benchmark_suite": suite,
        "evaluation_plan": plan.to_dict(),
        "checkpoint_id_declared_by_user": normalized_checkpoint_id,
        "unidentified_session_nonce": secrets.token_hex(16) if normalized_checkpoint_id is None else None,
        "code": {
            "evaluator_sha256": sha256_file(evaluator),
            "protocol_sha256": sha256_file(protocol_path),
        },
        "benchmark": {
            "module_sha256": sha256_file(benchmark_path),
            "task_order_sha256": canonical_json_sha256(list(task_names)),
            "task_classification_semantic_sha256": (
                classification.semantic_sha256 if classification is not None else None
            ),
            "package_versions": installed_versions(package_names),
        },
    }
    fingerprint = canonical_json_sha256(run_identity)
    stem = f"{suite}_{plan.protocol}_{plan.task_start}-{plan.task_end}_{fingerprint[:12]}"
    if plan.protocol == "plus":
        run_root = root / "plus" / "runs" / stem
        video_root = run_root / "videos" / suite
    else:
        run_root = root / "runs" / stem
        video_root = root / suite
    manifest_path = run_root / "manifest.json"
    summary_path = run_root / "summary.json"
    manifest_reference = manifest_path.relative_to(root).as_posix()
    breakdown = planned_breakdown(plan, task_metadata)
    classification_record = None
    if classification is not None:
        classification_record = {
            "path": classification.source,
            "sha256": classification.sha256,
            "semantic_sha256": classification.semantic_sha256,
        }
    manifest = load_or_create_manifest(
        {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "benchmark_suite": suite,
            "evaluation_plan": plan.to_dict(),
            "planned": breakdown,
            "run_fingerprint": fingerprint,
            "run_identity": run_identity,
            "prompt_source": (
                "benchmark task language" if plan.protocol == "original" else "BDDL :language from environment"
            ),
            "task_classification": classification_record,
        },
        manifest_path,
    )
    manifest_sha256 = sha256_file(manifest_path)
    return EvaluationRun(
        root,
        run_root,
        video_root,
        manifest_path,
        summary_path,
        manifest_reference,
        manifest_sha256,
        fingerprint,
        manifest,
    )


# Input: run layout and task index; output: compatible original or collision-free Plus result path.
def task_result_path(run: EvaluationRun, protocol: str, suite: str, task_index: int) -> Path:
    if protocol == "original":
        return run.output_root / f"{suite}_{task_index}.json"
    return run.run_root / "tasks" / f"{suite}_{task_index}.json"


# Input: run, plan, and partial results; output: atomic diagnostic/reportable summary.
def write_evaluation_summary(
    run: EvaluationRun,
    plan: EvaluationPlan,
    suite: str,
    task_results: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    completed = aggregate_task_results(task_results, plan.selection_unit)
    status = describe_evaluation_status(plan, completed)
    score_value = completed["observed_success_rate"] if status["reportable_as_full_suite_score"] else None
    summary = {
        "schema_version": 1,
        "benchmark_suite": suite,
        "protocol": plan.protocol,
        "run_fingerprint": run.run_fingerprint,
        "planned": plan.to_dict(),
        "completed": completed,
        "evaluation_status": status,
        "score": {
            "metric": "micro_success_rate",
            "value": score_value,
            "reportable": status["reportable_as_full_suite_score"],
            "reason": status["score_reason"],
        },
        "planned_breakdown": run.manifest["planned"],
        "provenance": {
            "manifest": run.manifest_reference,
            "manifest_sha256": run.manifest_sha256,
        },
    }
    write_json_atomic(summary, run.summary_path)
    return summary
