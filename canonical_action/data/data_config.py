"""Read source roots and sampling weights from the aligned dataset templates.

Replace example roots in canonical_action/config/data/*.json with local paths.
The public teacher training CLI takes an image-pair manifest.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


@dataclass
class DataConfig:
    train_roots: list[str] = field(default_factory=list)
    eval_roots: list[str] = field(default_factory=list)
    source_weights: str = ""          # "name=w,name=w"
    batch_ratios: str = ""            # "name=r,name=r"
    norm_dir: str | None = None
    camera_scale_json: str | None = None
    unit_px: float | None = None


def load_data_config(path: str) -> DataConfig:
    with open(path) as f:
        d = json.load(f)

    train = d.get("train_sources", [])
    roots, weights, ratios = [], [], []
    for i, s in enumerate(train):
        root = s["root"]
        if not os.path.isdir(root):
            raise FileNotFoundError(f"data_config train_sources[{i}] root not found: {root}")
        roots.append(root)
        name = s.get("name") or os.path.basename(root.rstrip("/"))
        # weight 1.0 is the neutral default (omitting a source == full weight); skip it
        # so the emitted --source-weights matches the historical "only down-weights" string.
        if "weight" in s and s["weight"] is not None and float(s["weight"]) != 1.0:
            weights.append(f"{name}={s['weight']}")
        if "batch_ratio" in s and s["batch_ratio"] is not None:
            ratios.append(f"{name}={s['batch_ratio']}")

    eval_roots = [s["root"] for s in d.get("eval_sources", [])]

    return DataConfig(
        train_roots=roots,
        eval_roots=eval_roots,
        source_weights=",".join(weights),
        batch_ratios=",".join(ratios),
        norm_dir=d.get("norm_dir"),
        camera_scale_json=d.get("camera_scale_json"),
        unit_px=d.get("unit_px"),
    )
