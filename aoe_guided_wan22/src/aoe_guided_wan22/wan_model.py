import torch

from .all_time_auxiliary import all_time_auxiliary_proxy


def train_loss(pipe, transformer, batch, config, device, step, teacher_loss=None):
    video = batch["video"].to(device=device, dtype=pipe.vae.dtype) / 127.5 - 1
    vae = pipe.vae
    with torch.no_grad():
        latent = vae.encode(video).latent_dist.mode()
        channels = latent.shape[1]
        mean = latent.new_tensor(vae.config.latents_mean).view(1, channels, 1, 1, 1)
        std = latent.new_tensor(vae.config.latents_std).view_as(mean)
        clean = (latent - mean) / std
        context, _ = pipe.encode_prompt(
            prompt=batch["prompt"], do_classifier_free_guidance=False,
            device=pipe.text_encoder.device, max_sequence_length=512,
        )
        context = context.to(device=device, dtype=torch.bfloat16)
    count, _, frames, height, width = clean.shape
    indices = torch.randint(len(pipe.scheduler.timesteps), (count,), device="cpu")
    sigma = pipe.scheduler.sigmas.cpu()[indices].to(device).view(-1, 1, 1, 1, 1)
    times = pipe.scheduler.timesteps.cpu()[indices].to(device)
    noise = torch.randn_like(clean)
    noisy = (1 - sigma) * clean + sigma * noise
    noisy[:, :, 0] = clean[:, :, 0]
    pt, ph, pw = pipe.transformer.config.patch_size
    if pt != 1 or height % ph or width % pw:
        raise ValueError("Incompatible TI2V patch geometry")
    token_times = times[:, None, None].expand(count, frames, height // ph * (width // pw)).clone()
    token_times[:, 0] = 0
    prediction = transformer(
        hidden_states=noisy.to(torch.bfloat16), timestep=token_times.flatten(1),
        encoder_hidden_states=context, return_dict=False,
    )[0].float()
    valid_frames = batch["aoe_future_count"].to(device)
    compression = pipe.vae_scale_factor_temporal
    valid_blocks = (valid_frames + compression - 1) // compression
    valid = torch.arange(1, frames, device=device)[None, :] <= valid_blocks[:, None]
    error = (prediction[:, :, 1:] - (noise - clean)[:, :, 1:]).square().mean((1, 3, 4))
    native = (error * valid).sum() / valid.sum().clamp_min(1)
    if teacher_loss is None:
        return native
    denoised = torch.cat([clean[:, :, :1], (noisy - sigma * prediction)[:, :, 1:]], dim=2)
    decoded = vae.decode((denoised * std + mean).to(vae.dtype), return_dict=False)[0]
    futures = decoded[:, :, 1:].float().add(1).mul(0.5).clamp(0, 1)
    aux = all_time_auxiliary_proxy(
        teacher_loss, batch["aoe_start_image"].to(device), futures,
        batch["aoe_future_image_gt"].to(device), batch["aoe_action"].to(device),
        batch["aoe_state"].to(device), batch["aoe_arm_mask"].to(device),
        valid_frames, batch["aoe_domain"], config["lambda_match"], config["lambda_gt"],
        config["lambda_roi"], min(1, (step + 1) / max(1, config["warmup"])),
        4.0, 10.0, config["pair_chunk"],
    )
    return native + aux.proxy_loss
