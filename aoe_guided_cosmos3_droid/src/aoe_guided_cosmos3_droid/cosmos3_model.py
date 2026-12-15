import torch

from .all_time_auxiliary import all_time_auxiliary_proxy


def video_velocity(pipe, transformer, noisy, timestep, prompt, config):
    device = noisy.device
    ids, _ = pipe.tokenize_prompt(prompt, num_frames=config["frames"], height=config["height"],
                                  width=config["width"], fps=config["fps"])
    text = pipe._prepare_text_segment(ids, device)
    vision = pipe._prepare_vision_segment(
        input_vision_tokens=noisy, has_image_condition=True, condition_frame_indexes=[0],
        mrope_offset=text["vision_start_temporal_offset"], vision_fps=config["fps"],
        curr=text["und_len"], device=device,
    )
    prediction, _, _ = transformer(
        input_ids=text["input_ids"], text_indexes=text["text_indexes"],
        position_ids=torch.cat((text["text_mrope_ids"], vision["vision_mrope_ids"]), dim=1),
        und_len=text["und_len"], sequence_length=text["und_len"] + vision["num_vision_tokens"],
        vision_tokens=[noisy.to(torch.bfloat16)], vision_token_shapes=vision["vision_token_shapes"],
        vision_sequence_indexes=vision["vision_sequence_indexes"],
        vision_mse_loss_indexes=vision["vision_mse_loss_indexes"],
        vision_timesteps=timestep.expand(vision["num_noisy_vision_tokens"]),
        vision_noisy_frame_indexes=vision["vision_noisy_frame_indexes"], return_dict=False,
    )
    return prediction[0].float()


def train_loss(pipe, transformer, batch, config, device, step, teacher_loss=None):
    video = batch["video"].to(device=device, dtype=torch.float32) / 127.5 - 1
    if video.shape[0] != 1:
        raise ValueError("Expected one packed video sequence")
    n = int(batch["aoe_future_count"].item())
    compression = pipe.vae_scale_factor_temporal
    future_blocks = (n + compression - 1) // compression
    with torch.no_grad():
        clean = pipe._encode_video(video[:, :, :1 + future_blocks * compression]).float()
    if n < 1 or clean.shape[2] != future_blocks + 1:
        raise ValueError("Video and canonical-action horizons do not agree")
    sigma = torch.rand((), device=device, dtype=torch.float32)
    shift = config.get("flow_shift", 1.0)
    sigma = shift * sigma / (1 + (shift - 1) * sigma)
    noise = torch.randn_like(clean)
    noisy = torch.lerp(clean, noise, sigma)
    noisy[:, :, :1] = clean[:, :, :1]
    timestep = sigma * pipe.scheduler.config.num_train_timesteps
    pred = video_velocity(pipe, transformer, noisy, timestep, batch["prompt"][0], config)
    native = (pred[:, :, 1:] - (noise - clean)[:, :, 1:]).square().mean()
    if teacher_loss is None:
        return native
    clean_pred = torch.cat((clean[:, :, :1], (noisy - sigma * pred)[:, :, 1:]), dim=2)
    mean = pipe._vae_latents_mean.to(clean_pred).view(1, -1, 1, 1, 1)
    inv_std = pipe._vae_latents_inv_std.to(clean_pred).view_as(mean)
    decoded = pipe.vae.decode((clean_pred / inv_std + mean).to(pipe.vae.dtype), return_dict=False)[0]
    futures = decoded[:, :, 1:n+1].float().add(1).mul(0.5).clamp(0, 1)
    aux = all_time_auxiliary_proxy(
        teacher_loss, batch["aoe_start_image"].to(device), futures,
        batch["aoe_future_image_gt"].to(device), batch["aoe_action"].to(device),
        batch["aoe_state"].to(device), batch["aoe_arm_mask"].to(device),
        batch["aoe_future_count"], batch["aoe_domain"], config["lambda_match"],
        config["lambda_gt"], config["lambda_roi"], min(1, (step + 1) / max(1, config["warmup"])),
        4.0, 10.0, config["pair_chunk"],
    )
    return native + aux.proxy_loss

