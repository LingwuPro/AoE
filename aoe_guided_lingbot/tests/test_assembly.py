import json
import runpy
from pathlib import Path

import pytest


def test_repeat_assembly_is_safe_and_distinguishes_checkpoints(tmp_path):
    script = Path(__file__).resolve().parents[1] / "tools" / "assemble_checkpoint.py"
    assemble = runpy.run_path(str(script))["assemble"]
    for component in ("vae", "tokenizer", "text_encoder"):
        (tmp_path / "base" / component).mkdir(parents=True)
    for run in ("first", "second"):
        trained = tmp_path / run / "transformer"
        trained.mkdir(parents=True)
        (trained / "config.json").write_text('{"attn_mode": "flex"}')
        (trained / "model.safetensors").touch()
    output = tmp_path / "assembled"
    for _ in range(2):
        assert assemble(tmp_path / "base", tmp_path / "first", output) == output.resolve()
    with pytest.raises(FileExistsError):
        assemble(tmp_path / "base", tmp_path / "second", output)
    weights = output / "transformer" / "model.safetensors"
    assert weights.resolve() == (tmp_path / "first" / "transformer" / weights.name).resolve()
    assert json.loads((output / "transformer" / "config.json").read_text())["attn_mode"] == "torch"
    assert json.loads((weights.resolve().parent / "config.json").read_text())["attn_mode"] == "flex"
