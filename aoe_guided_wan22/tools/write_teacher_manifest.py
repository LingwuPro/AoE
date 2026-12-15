"""Write the runtime contract for a frozen AoE teacher."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


# Input is checkpoint/data artifact paths; output is a non-gating teacher manifest.
def main() -> None:
    """Record the frozen-teacher contract without imposing metric thresholds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--confidence", type=Path, required=True)
    parser.add_argument("--alignment-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.checkpoint, args.confidence, args.alignment_manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = {
        "stage": "stage1",
        "status": "trained_and_frozen",
        "checkpoint": str(args.checkpoint.resolve()),
        "confidence_table": str(args.confidence.resolve()),
        "alignment_manifest": str(args.alignment_manifest.resolve()),
        "action_space": "camera_pixel_absuv_dz_dual",
        "action_shape": [2, 12],
        "flow_path": "a_tau=(1-action_tau)*noise+action_tau*action",
        "runtime_freeze_required": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
