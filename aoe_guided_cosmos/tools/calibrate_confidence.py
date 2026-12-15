"""Run shared AoE calibration using this adapter's video-pair dataset."""

from aoe_idm.calibration import main
from aoe_guided_cosmos.pair_dataset import CanonicalPairDataset


if __name__ == "__main__":
    main(dataset_cls=CanonicalPairDataset)
