"""Hydra CLI for AoE-guided FastWAM training."""

import hydra
from fastwam.utils.config_resolvers import register_default_resolvers
from omegaconf import DictConfig

from aoe_guided_fastwam.runtime import run_training

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Input is a Hydra config; output is the corresponding training run.
    run_training(cfg)


if __name__ == "__main__":
    main()
