"""Small numerical and replay-cohort checks without simulator dependencies."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from evaluation import pass_at_k, training_cost
from evaluation.video_quality import frechet


def run_sweep(tmp_path, monkeypatch, rows):
    path = tmp_path / "summary.json"
    cohort = tmp_path / "resets.txt"
    path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    cohort.write_text("a\nb\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pass_at_k", str(path), "--cohort", str(cohort), "--k", "1", "2"])
    pass_at_k.main()


def test_replay_counts_first_k_by_index_not_file_order(tmp_path, monkeypatch, capsys):
    rows = [["a__s1", "closedloop", True], ["b__s0", "closedloop", True],
            ["b__s1", "closedloop", False], ["a__s0", "closedloop", False]]
    run_sweep(tmp_path, monkeypatch, rows)
    one, two = map(json.loads, capsys.readouterr().out.splitlines())
    assert one["successes"] == 1 and one["success_pct"] == 50
    assert two["successes"] == two["episodes"] == 2


@pytest.mark.parametrize("tags", [
    ["a__s0", "a__s1", "b__s1"], ["a__s0", "a__s1", "b__s0", "b__s0"],
    ["a__s0", "a__s1"], ["a__s0", "a__s1", "b__s0", "b__s1", "c__s0"],
])
def test_bad_cohort_fails(tmp_path, monkeypatch, tags):
    with pytest.raises(ValueError):
        run_sweep(tmp_path, monkeypatch, [[tag, "closedloop", False] for tag in tags])


def test_frechet_translation_and_nonfinite_data():
    x = np.array([[0., 2.], [1., 4.], [2., 3.]])
    assert frechet(x, x + [3., 4.]) == pytest.approx(25.)
    assert frechet(x[:, :1], x[:, :1]) == pytest.approx(0.)
    with pytest.raises(ValueError):
        frechet(x, np.full_like(x, np.nan))


def test_no_profile_output_leaves_cuda_untouched(monkeypatch):
    monkeypatch.delenv("AOE_PROFILE_OUTPUT", raising=False)
    monkeypatch.setattr(training_cost, "window", None)
    training_cost.finish_update()
    assert training_cost.window is None


def test_robotwin_folds_partition_tasks():
    root = Path(__file__).resolve().parents[2] / "splits"
    all_tasks, left, right = [(root / f"robotwin_{name}.txt").read_text().splitlines()
                              for name in ("all", "group1", "group2")]
    assert len(set(all_tasks)) == len(all_tasks) == 50
    assert len(set(left)) == len(set(right)) == 25
    assert not set(left).intersection(right)
    assert set(left + right) == set(all_tasks)
