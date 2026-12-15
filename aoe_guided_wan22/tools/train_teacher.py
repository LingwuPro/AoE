"""Run shared AoE training using this adapter's video-pair dataset."""

from aoe_idm.training import main
from aoe_guided_wan22.pair_dataset import CanonicalPairDataset


if __name__ == "__main__":
    main(dataset_cls=CanonicalPairDataset)
