"""Run the official RoboTwin client against an explicit environment root."""

from __future__ import annotations

import os
import sys
from pathlib import Path


# Input is the original client argv plus environment paths; output is one official RoboTwin evaluation process.
def main() -> None:
    """Patch only the official path placeholder in memory and leave vendor/environment code untouched."""
    vendor_root = Path(os.environ["LINGBOT_VENDOR_ROOT"])
    robotwin_root = Path(os.environ["ROBOTWIN_ROOT"])
    source_path = vendor_root / "evaluation" / "robotwin" / "eval_polict_client_openpi.py"
    sys.path.insert(0, str(vendor_root))
    placeholder = 'Path("/path/to/your/robowin")'
    source = source_path.read_text(encoding="utf-8")
    if source.count(placeholder) != 1:
        raise RuntimeError("official RoboTwin client path placeholder was not found exactly once")
    source = source.replace(placeholder, f"Path({str(robotwin_root.resolve())!r})")
    namespace = {"__name__": "__main__", "__file__": str(source_path), "__package__": None}
    exec(compile(source, str(source_path), "exec"), namespace)  # noqa: S102


if __name__ == "__main__":
    main()
