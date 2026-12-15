from __future__ import annotations

import json
from pathlib import Path

import pytest

from aoe_guided_fastwam.libero_protocol import (
    EvaluationProtocolError,
    TaskMetadata,
    aggregate_task_results,
    canonical_json_sha256,
    create_evaluation_run,
    describe_evaluation_status,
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


# Input: protocol defaults; output: official original and Plus denominators.
def test_protocol_defaults_and_shape_validation() -> None:
    original = resolve_evaluation_plan("original", 10)
    plus = resolve_evaluation_plan("plus", 2402)
    assert original.denominator == 500
    assert plus.denominator == 2402
    assert original.selection_unit == "task"
    assert plus.selection_unit == "variant"
    validate_benchmark_shape("original", 10, "libero_spatial")
    validate_benchmark_shape("plus", 2402, "libero_spatial")
    with pytest.raises(EvaluationProtocolError):
        resolve_evaluation_plan("plus", 2402, test_num=50)
    with pytest.raises(EvaluationProtocolError):
        validate_benchmark_shape("plus", 10, "libero_spatial")


# Input: full and sliced plans; output: exhaustive non-overlapping worker partitions.
def test_worker_task_partition() -> None:
    plan = resolve_evaluation_plan("plus", 2519)
    first = resolve_worker_task_indices(plan, 0, 2)
    second = resolve_worker_task_indices(plan, 1, 2)
    assert (first.start, first.stop) == (0, 1259)
    assert (second.start, second.stop) == (1259, 2519)
    assert list(first) + list(second) == list(plan.task_indices)
    sliced = resolve_evaluation_plan("original", 10, task_range=(2, 8))
    assert list(resolve_worker_task_indices(sliced, 1, 3)) == [4, 5]
    with pytest.raises(EvaluationProtocolError):
        resolve_worker_task_indices(plan, 2, 2)


# Input: synthetic Plus classification; output: exact order and metadata validation.
def test_plus_classification_alignment(tmp_path: Path) -> None:
    payload = {
        "suite": [
            {"id": 1, "name": "a", "category": "Camera", "difficulty_level": 2},
            {"id": 2, "name": "b", "category": "Noise", "difficulty_level": None},
        ]
    }
    path = tmp_path / "classification.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    bundle = load_plus_task_metadata(
        path,
        "suite",
        ["a", "b"],
        expected_semantic_sha256=canonical_json_sha256(payload),
    )
    assert [item.name for item in bundle.tasks] == ["a", "b"]
    assert [item.difficulty_level for item in bundle.tasks] == [2, None]
    with pytest.raises(EvaluationProtocolError):
        load_plus_task_metadata(path, "suite", ["b", "a"], expected_semantic_sha256=None)


# Input: benchmark and BDDL prompt strings; output: protocol-specific prompt source.
def test_prompt_source_is_protocol_specific() -> None:
    assert resolve_prompt("original", "benchmark prompt", None) == "benchmark prompt"
    assert resolve_prompt("plus", "metadata filename", "bddl prompt") == "bddl prompt"
    with pytest.raises(EvaluationProtocolError):
        resolve_prompt("plus", "metadata filename", "")


# Input: partial, shard, and complete results; output: score only for complete canonical suite.
def test_reportability_and_breakdowns() -> None:
    full_plan = resolve_evaluation_plan("plus", 2)
    one_result = [
        {
            "successes": 1,
            "denominator": 1,
            "category": "Camera",
            "difficulty_level": 2,
        }
    ]
    partial = aggregate_task_results(one_result, "variant")
    assert partial["by_category"]["Camera"]["observed_success_rate"] == 1.0
    assert partial["by_difficulty"]["2"]["denominator"] == 1
    assert not describe_evaluation_status(full_plan, partial)["reportable_as_full_suite_score"]
    complete = aggregate_task_results(
        one_result
        + [
            {
                "successes": 0,
                "denominator": 1,
                "category": "Noise",
                "difficulty_level": 4,
            }
        ],
        "variant",
    )
    assert describe_evaluation_status(full_plan, complete)["reportable_as_full_suite_score"]
    shard_plan = resolve_evaluation_plan("plus", 2, task_range=(0, 1))
    assert describe_evaluation_status(shard_plan, partial)["status"] == "complete_shard"


# Input: one temporary run; output: atomic partial resume and non-reportable summary.
def test_result_lifecycle(tmp_path: Path) -> None:
    evaluator = tmp_path / "evaluator.py"
    benchmark_module = tmp_path / "benchmark.py"
    evaluator.write_text("evaluator", encoding="utf-8")
    benchmark_module.write_text("benchmark", encoding="utf-8")
    plan = resolve_evaluation_plan("original", 10, task_range=(0, 1), test_num=2)
    metadata = tuple(TaskMetadata(index + 1, f"task_{index}", "Original LIBERO", None) for index in range(10))
    run = create_evaluation_run(
        framework="test",
        output_root=tmp_path / "output",
        suite="libero_10",
        plan=plan,
        checkpoint_id="model@1",
        task_names=[item.name for item in metadata],
        task_metadata=metadata,
        evaluator_path=evaluator,
        benchmark_module_path=benchmark_module,
        classification=None,
        package_names=(),
    )
    path = task_result_path(run, "original", "libero_10", 0)
    fields = {
        "protocol": "original",
        "suite": "libero_10",
        "task_index": 0,
        "task_id": 1,
        "task_name": "task_0",
        "category": "Original LIBERO",
        "difficulty_level": None,
    }
    result = {
        **fields,
        "prompt": "task zero",
        "successes": 1,
        "denominator": 1,
        "success_rate": 1.0,
        "run_fingerprint": run.run_fingerprint,
        "provenance": {
            "manifest": run.manifest_reference,
            "manifest_sha256": run.manifest_sha256,
        },
    }
    write_json_atomic(result, path)
    resumed = load_resumable_task_result(
        path,
        run_fingerprint=run.run_fingerprint,
        manifest_reference=run.manifest_reference,
        manifest_sha256=run.manifest_sha256,
        expected_task_fields=fields,
        trials_per_task=2,
    )
    assert resumed == result
    summary = write_evaluation_summary(run, plan, "libero_10", [result])
    assert summary["completed"]["observed_success_rate"] == 1.0
    assert summary["score"]["value"] is None
    assert summary["score"]["reason"] == "incomplete_run"
