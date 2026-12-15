"""Launch the official LingBot inference server with isolated runtime configuration."""

from __future__ import annotations

import argparse
import copy
import importlib
import sys
from pathlib import Path
from types import ModuleType


# Input is the official server source; output is a loaded module with an optional legacy typo repaired in memory.
def load_server_module(source_path: Path) -> ModuleType:
    """Execute server source with only compatibility and safe-artifact path fixes."""
    source = source_path.read_text(encoding="utf-8")
    malformed = "        else:\n        else:\n            input_dict['grid_id']"
    corrected = "        else:\n            input_dict['grid_id']"
    unsafe_artifact_code = (
        "        self.exp_name = f\"{prompt}_{time.strftime('%Y%m%d_%H%M%S')}\" if prompt else \"default\"\n"
        "        self.exp_save_root = os.path.join(self.save_root, 'real', self.exp_name)\n"
        "        os.makedirs(self.exp_save_root, exist_ok=True)"
    )
    safe_artifact_code = (
        "        prompt_digest = hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:16] if prompt else 'default'\n"
        "        self.exp_name = f\"prompt_{prompt_digest}_{time.time_ns()}\" if prompt else \"default\"\n"
        "        self.exp_save_root = os.path.join(self.save_root, 'real', self.exp_name)\n"
        "        os.makedirs(self.exp_save_root, exist_ok=True)\n"
        "        if prompt is not None:\n"
        "            with open(os.path.join(self.exp_save_root, 'prompt.txt'), 'w', encoding='utf-8') as prompt_file:\n"
        "                prompt_file.write(prompt)"
    )
    if "self.exp_save_root" in source or "self.exp_name" in source:
        if source.count(unsafe_artifact_code) != 1:
            raise RuntimeError("Unexpected LingBot server artifact path; refusing an unverified rewrite.")
        source = source.replace(unsafe_artifact_code, "        import hashlib\n" + safe_artifact_code, 1)
    try:
        code = compile(source, str(source_path), "exec")
    except SyntaxError:
        if source.count(malformed) != 1:
            raise
        source = source.replace(malformed, corrected)
        code = compile(source, str(source_path), "exec")
    module = ModuleType("isolated_lingbot_server")
    module.__file__ = str(source_path)
    module.__package__ = ""
    exec(code, module.__dict__)  # noqa: S102
    return module


# Input is CLI model/benchmark/network configuration; output is one native LingBot action server.
def main() -> None:
    """Override only runtime paths and preserve the benchmark-native inference graph."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=("libero", "robotwin"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--save-root", type=Path, required=True)
    args = parser.parse_args()
    wan_root = args.vendor_root / "wan_va"
    sys.path.insert(0, str(wan_root))
    sys.path.insert(0, str(args.vendor_root))
    configs_module = importlib.import_module("configs")
    VA_CONFIGS = configs_module.VA_CONFIGS
    config = copy.deepcopy(VA_CONFIGS[args.benchmark])
    config.wan22_pretrained_model_name_or_path = str(args.model.resolve())
    config.save_root = str(args.save_root.resolve())
    config.infer_mode = "server"
    config.enable_offload = False
    config.port = args.port
    VA_CONFIGS[args.benchmark] = config
    source_path = wan_root / "wan_va_server.py"
    module = load_server_module(source_path)
    module.init_logger()
    server_args = argparse.Namespace(config_name=args.benchmark, port=args.port, save_root=str(args.save_root.resolve()))
    module.run(server_args)


if __name__ == "__main__":
    main()
