"""Count successes among the first k candidates per reset on a fixed cohort."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--k", nargs="+", type=int, default=[1, 5, 10, 25, 50])
    args = parser.parse_args()
    if min(args.k) < 1:
        parser.error("candidate budgets must be positive")
    cohort = args.cohort.read_text(encoding="utf-8").splitlines()
    if len(set(cohort)) != len(cohort) or not cohort or any(not s.strip() or s.strip() != s for s in cohort):
        raise ValueError("Expected one unique reset identifier per line")
    outcomes = defaultdict(dict)
    for path in args.summaries:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("n", len(summary["rows"])) != len(summary["rows"]):
            raise ValueError(f"Reported replay count disagrees with rows in {path}")
        for tag, mode, success in summary["rows"]:
            if mode != "closedloop" or type(success) is not bool or not isinstance(tag, str):
                raise ValueError(f"Invalid replay result: {tag}")
            match = re.fullmatch(r"(.+)__s(\d+)", tag)
            reset, candidate = (match[1], int(match[2])) if match else (tag, 0)
            if candidate in outcomes[reset]:
                raise ValueError(f"Duplicate result: {tag}")
            outcomes[reset][candidate] = success
    if set(cohort) != outcomes.keys():
        raise ValueError("Replay coverage differs from the specified initial states")
    for reset, trials in outcomes.items():
        if any(i not in trials for i in range(max(args.k))):
            raise ValueError(f"Incomplete candidate sweep for {reset}")
    for k in args.k:
        wins = sum(any(trials[i] for i in range(k)) for trials in outcomes.values())
        print(json.dumps({"k": k, "successes": wins, "episodes": len(cohort),
                          "success_pct": 100 * wins / len(cohort)}))


if __name__ == "__main__":
    main()
