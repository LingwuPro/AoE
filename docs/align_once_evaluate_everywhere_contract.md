# How VITA uses the frozen teacher

[Paper](https://arxiv.org/abs/2610.16641) · [Train a teacher](guide.md) · [Backbone recipes](../README.md#train-and-evaluate)

## Two frames, two roles

[The teacher](../aoe_idm/teacher_architecture.py) has two independent DINOv3 ViT-L/16 image towers. A 16-block action expert reads 32 future queries and one query per arm. Each arm has one token containing start and end UV, depth change, six rotation values and the gripper target. Use the matching camera calibration to construct labels and to [reconstruct endpoints](../canonical_action/README.md).

During evaluation, [the sampler](../aoe_idm/inference.py) starts from noise and integrates the predicted velocity. During training, [VITA](../aoe_idm/losses.py) compares velocities at a shared flow time. This permits a differentiable training signal without running the entire sampler.

## One paired training example

1. Keep the starting RGB image, state, target action, valid-arm mask and domain fixed. Sample one [linear flow](../aoe_idm/action_flow.py) using the same noise and time for both branches.
2. Run the recorded future through frozen AoE under `torch.no_grad()`. Run the decoded model prediction through the same AoE with image gradients enabled.
3. Compare the two velocities with a robust matching loss. Compare the predicted branch with the target velocity using [calibrated and online confidence](../aoe_idm/confidence.py). The default dimension weights exclude start UV. Ignore inactive arms and padded timesteps.
4. Use the demonstrated endpoint to center the [gripper region](../aoe_idm/roi.py). The reference configuration uses a Gaussian width of 10 pixels, a multiplier of 4 and normalized mean-one weights. The world-model recipe adds the matching and target losses at weight 1 each and the region term at 0.1 to the native loss.

AoE and the VAE stay frozen. Gradients on generated pixels can pass through both to reach the trainable video model. LingBot-VA and FastWAM retain their native action losses and execution paths. FastWAM isolates action-only parameters from auxiliary gradients. The [CPU tests](../tests/test_teacher.py) exercise both branches with a reduced-width model.

## Evaluation boundaries

For a task split, construct the teacher and validation calibration on the appropriate sources. Keep the sampling schedule and camera geometry consistent across recorded and generated frames. The model cards document each release's training step and sampling schedule. For adapter-specific windows, batch sizes, launch flags and simulator requirements, use the [individual recipes](../README.md#train-and-evaluate).
