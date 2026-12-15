"""Aggregate standard LIBERO or RoboTwin success files without filtering failed episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# Input is an evaluation result tree; output is micro and task-macro success statistics.
def main() -> None:
    """Count every recorded trial directly, including tasks with zero successes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = sorted(args.root.rglob("res.json"))
    candidates.extend(sorted(path for path in args.root.glob("*.json") if path.name != args.output.name))
    rows = []
    for path in candidates:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "succ_num" not in payload or "total_num" not in payload:
            continue
        total = float(payload["total_num"])
        success = float(payload["succ_num"])
        rows.append({"path": str(path), "success": success, "total": total, "rate": success / total})
    if not rows:
        raise ValueError(f"no success result files found under {args.root}")
    total_success = sum(row["success"] for row in rows)
    total_trials = sum(row["total"] for row in rows)
    payload = {
        "result_files": len(rows),
        "successes": total_success,
        "trials": total_trials,
        "micro_success_rate": total_success / total_trials,
        "task_macro_success_rate": sum(row["rate"] for row in rows) / len(rows),
        "tasks": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in payload.items() if key != "tasks"}, indent=2))


if __name__ == "__main__":
    main()
