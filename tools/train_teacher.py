"""Fine-tune a teacher on an RGB pair manifest."""

from aoe_idm.training import main, masked_flow_loss

__all__ = ["main", "masked_flow_loss"]


if __name__ == "__main__":
    main()
