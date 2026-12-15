"""Dual DINOv3 encoders and a flow-matching action expert for AoE."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn
from transformers import AutoModel
from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig


@dataclass(frozen=True)
class AoEArchitectureConfig:
    image_size: int = 224
    num_views: int = 2
    vision_dim: int = 1024
    action_dim: int = 12
    num_arms: int = 2
    state_dim: int = 18
    inner_dim: int = 1536
    num_heads: int = 32
    head_dim: int = 48
    num_layers: int = 16
    future_tokens: int = 32
    hidden_size: int = 1024
    timestep_buckets: int = 1000
    vision_layers: int = 24
    vision_heads: int = 16


# Input is an axis width; output is inverse frequencies [axis_width/2].
def _axis_frequencies(axis_width: int, base: float) -> torch.Tensor:
    """Build the axial RoPE frequency table."""
    count = axis_width // 2
    return base ** (-torch.arange(count, dtype=torch.float32) / count)


# Input is [...,D]; output is [...,D] with paired halves rotated.
def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    """Apply the GPT-NeoX half rotation."""
    half = value.shape[-1] // 2
    return torch.cat((-value[..., half:], value[..., :half]), dim=-1)


# Inputs are attention values [B,H,L,D], positions [B,L], and frequencies; output has the same shape.
def _apply_rope(value: torch.Tensor, position: torch.Tensor, frequencies: torch.Tensor) -> torch.Tensor:
    """Apply one-dimensional rotary position encoding."""
    angle = position[..., None].float() * frequencies
    embedding = torch.cat((angle, angle), dim=-1)
    cosine = embedding.cos().unsqueeze(1).to(value.dtype)
    sine = embedding.sin().unsqueeze(1).to(value.dtype)
    return value * cosine + _rotate_half(value) * sine


# Inputs are attention values [B,H,L,D] and positions [B,L,2]; output has the same shape.
def apply_axial_rope(
    value: torch.Tensor, positions: torch.Tensor, row_frequencies: torch.Tensor, column_frequencies: torch.Tensor
) -> torch.Tensor:
    """Apply two-dimensional axial RoPE."""
    half = value.shape[-1] // 2
    row = _apply_rope(value[..., :half], positions[..., 0], row_frequencies)
    column = _apply_rope(value[..., half:], positions[..., 1], column_frequencies)
    return torch.cat((row, column), dim=-1)


class CrossAttentionRoPE2D(nn.Module):
    def __init__(
        self,
        num_views: int,
        grid: int,
        prefix_tokens: int,
        query_tokens: int,
        head_dim: int,
        key_extras: int,
        base: float = 100.0,
    ):
        super().__init__()
        self.query_tokens = query_tokens
        self.key_extras = key_extras
        self.tokens_per_view = prefix_tokens + grid * grid
        self.num_views = num_views
        axis_width = head_dim // 2
        self.register_buffer("row_frequencies", _axis_frequencies(axis_width, base), persistent=False)
        self.register_buffer("column_frequencies", _axis_frequencies(axis_width, base), persistent=False)
        rows = torch.arange(grid).repeat_interleave(grid)
        columns = torch.arange(grid).repeat(grid)
        patch_positions = torch.stack((rows, columns), dim=-1).float()
        view_positions = torch.cat((torch.zeros(prefix_tokens, 2), patch_positions), dim=0)
        key_positions = torch.cat((view_positions.repeat(num_views, 1), torch.zeros(key_extras, 2)), dim=0)
        self.register_buffer("key_positions", key_positions, persistent=False)
        self.query_pos = nn.Parameter(torch.full((query_tokens, 2), (grid - 1) / 2.0))

    # Inputs follow diffusers Attention; output is attended hidden states [B,L,D].
    def __call__(
        self,
        attention: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args: object,
        **kwargs: object,
    ) -> torch.Tensor:
        """Run scaled dot-product attention with spatial RoPE on cross attention."""
        del temb, args, kwargs
        residual = hidden_states
        is_cross = encoder_hidden_states is not None
        batch, query_length, _ = hidden_states.shape
        key_value = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        key_length = key_value.shape[1]
        if attention_mask is not None:
            attention_mask = attention.prepare_attention_mask(attention_mask, key_length, batch)
            attention_mask = attention_mask.view(batch, attention.heads, -1, attention_mask.shape[-1])
        query = attention.to_q(hidden_states)
        if attention.norm_cross and is_cross:
            key_value = attention.norm_encoder_hidden_states(key_value)
        key = attention.to_k(key_value)
        value = attention.to_v(key_value)
        head_dim = key.shape[-1] // attention.heads
        query = query.view(batch, -1, attention.heads, head_dim).transpose(1, 2)
        key = key.view(batch, -1, attention.heads, head_dim).transpose(1, 2)
        value = value.view(batch, -1, attention.heads, head_dim).transpose(1, 2)
        expected_keys = self.num_views * self.tokens_per_view + self.key_extras
        if is_cross and query_length == self.query_tokens and key_length == expected_keys:
            query_positions = self.query_pos.unsqueeze(0).expand(batch, -1, -1)
            key_positions = self.key_positions.unsqueeze(0).expand(batch, -1, -1)
            query = apply_axial_rope(query, query_positions, self.row_frequencies, self.column_frequencies)
            key = apply_axial_rope(key, key_positions, self.row_frequencies, self.column_frequencies)
        hidden_states = F.scaled_dot_product_attention(
            query.contiguous(), key.contiguous(), value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        hidden_states = hidden_states.transpose(1, 2).reshape(batch, -1, attention.heads * head_dim).to(query.dtype)
        hidden_states = attention.to_out[1](attention.to_out[0](hidden_states))
        if attention.residual_connection:
            hidden_states = hidden_states + residual
        return hidden_states / attention.rescale_output_factor


class AdaptiveLayerNorm(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 2 * embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim, eps=1e-5, elementwise_affine=False)

    # Inputs are tokens [B,L,D] and time embedding [B,D]; output is normalized tokens.
    def forward(self, tokens: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        """Apply time-conditioned scale and shift."""
        scale, shift = self.linear(self.silu(time_embedding)).chunk(2, dim=1)
        return self.norm(tokens) * (1.0 + scale[:, None]) + shift[:, None]


class TransformerBlock(nn.Module):
    def __init__(self, config: AoEArchitectureConfig, cross_attention_dim: int | None):
        super().__init__()
        self.norm1 = AdaptiveLayerNorm(config.inner_dim)
        self.attn1 = Attention(
            query_dim=config.inner_dim,
            heads=config.num_heads,
            dim_head=config.head_dim,
            dropout=0.2,
            bias=True,
            cross_attention_dim=cross_attention_dim,
            out_bias=True,
        )
        self.norm3 = nn.LayerNorm(config.inner_dim, eps=1e-5, elementwise_affine=False)
        self.ff = FeedForward(
            config.inner_dim,
            dropout=0.2,
            activation_fn="gelu-approximate",
            final_dropout=True,
            bias=True,
        )
        self.final_dropout = nn.Dropout(0.2)

    # Inputs are tokens [B,L,D], condition [B,S,C], and time [B,D]; output is [B,L,D].
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None,
        time_embedding: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run one adaptive-attention and feed-forward block."""
        normalized = self.norm1(hidden_states, time_embedding)
        attended = self.attn1(
            normalized,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        hidden_states = hidden_states + self.final_dropout(attended)
        return hidden_states + self.ff(self.norm3(hidden_states))


class TimeEncoder(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    # Input is discrete timesteps [B]; output is embeddings [B,D].
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Encode discrete action-flow timesteps."""
        dtype = next(self.parameters()).dtype
        return self.timestep_embedder(self.time_proj(timesteps).to(dtype))


class ActionDiT(nn.Module):
    def __init__(self, config: AoEArchitectureConfig):
        super().__init__()
        self.timestep_encoder = TimeEncoder(config.inner_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(config, config.vision_dim if index % 2 == 0 else None)
                for index in range(config.num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(config.inner_dim, eps=1e-6, elementwise_affine=False)
        self.proj_out_1 = nn.Linear(config.inner_dim, 2 * config.inner_dim)
        self.proj_out_2 = nn.Linear(config.inner_dim, config.inner_dim)

    # Inputs are action tokens [B,L,D], vision [B,S,C], timestep [B]; output is [B,L,D].
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run interleaved cross/self attention blocks."""
        time_embedding = self.timestep_encoder(timestep)
        for index, block in enumerate(self.transformer_blocks):
            condition = None if index % 2 == 1 else encoder_hidden_states
            mask = None if index % 2 == 1 else encoder_attention_mask
            hidden_states = block(hidden_states, condition, time_embedding, mask)
        shift, scale = self.proj_out_1(F.silu(time_embedding)).chunk(2, dim=1)
        hidden_states = self.norm_out(hidden_states) * (1.0 + scale[:, None]) + shift[:, None]
        return self.proj_out_2(hidden_states)


class SinusoidalActionTime(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    # Input is timesteps [B,T]; output is encodings [B,T,D].
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Encode action timestamps with fixed sinusoidal frequencies."""
        half = self.embedding_dim // 2
        exponent = -torch.arange(half, dtype=torch.float32, device=timesteps.device) * (math.log(10000.0) / half)
        frequency = timesteps.float().unsqueeze(-1) * exponent.exp()
        return torch.cat((frequency.sin(), frequency.cos()), dim=-1)


class ActionEncoder(nn.Module):
    def __init__(self, action_dim: int, hidden_size: int):
        super().__init__()
        self.W1 = nn.Linear(action_dim, hidden_size)
        self.W2 = nn.Linear(2 * hidden_size, hidden_size)
        self.W3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalActionTime(hidden_size)

    # Inputs are actions [B,T,A] and timesteps [B]; output is action tokens [B,T,D].
    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        """Embed noisy actions and action-flow time."""
        expanded = timesteps[:, None].expand(-1, actions.shape[1])
        action_embedding = self.W1(actions)
        time_embedding = self.pos_encoding(expanded).to(action_embedding.dtype)
        return self.W3(F.silu(self.W2(torch.cat((action_embedding, time_embedding), dim=-1))))


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.l1 = nn.Linear(input_dim, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, output_dim)

    # Input is [...,input_dim]; output is [...,output_dim].
    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Apply a two-layer ReLU MLP."""
        return self.l2(F.relu(self.l1(value)))


class DualDINO(nn.Module):
    def __init__(self, config: AoEArchitectureConfig):
        super().__init__()
        dino_config = DINOv3ViTConfig(
            image_size=config.image_size,
            patch_size=16,
            num_channels=3,
            hidden_size=config.vision_dim,
            intermediate_size=4 * config.vision_dim,
            num_hidden_layers=config.vision_layers,
            num_attention_heads=config.vision_heads,
            hidden_act="gelu",
            attention_dropout=0.0,
            layer_norm_eps=1e-5,
            layerscale_value=1.0,
            drop_path_rate=0.0,
            use_gated_mlp=False,
            rope_theta=100.0,
            query_bias=True,
            key_bias=False,
            value_bias=True,
            proj_bias=True,
            mlp_bias=True,
            num_register_tokens=4,
            pos_embed_rescale=2.0,
        )
        self.dinos = nn.ModuleList([AutoModel.from_config(dino_config) for _ in range(config.num_views)])
        self.view_embed = nn.Parameter(torch.zeros(config.num_views, config.vision_dim))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.image_size = config.image_size

    # Input is one image [B,3,H,W]; output is DINO tokens [B,201,1024].
    def _encode(self, image: torch.Tensor, index: int) -> torch.Tensor:
        """Resize, normalize, and encode one view."""
        if image.shape[-2:] != (self.image_size, self.image_size):
            image = F.interpolate(image, (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        normalized = (image - self.mean) / self.std
        return self.dinos[index](normalized).last_hidden_state + self.view_embed[index]

    # Inputs are start/end images [B,3,H,W]; output is concatenated tokens [B,402,1024].
    def forward(self, start_image: torch.Tensor, end_image: torch.Tensor) -> torch.Tensor:
        """Encode both independent visual streams."""
        return torch.cat((self._encode(start_image, 0), self._encode(end_image, 1)), dim=1)


class ActionExpert(nn.Module):
    def __init__(self, config: AoEArchitectureConfig):
        super().__init__()
        self.config = config
        self.model = ActionDiT(config)
        self.action_encoder = ActionEncoder(config.action_dim, config.inner_dim)
        self.action_decoder = MLP(config.inner_dim, config.hidden_size, config.action_dim)
        self.state_encoder = MLP(config.state_dim // config.num_arms, config.hidden_size, config.vision_dim)
        self.future_tokens = nn.Embedding(config.future_tokens, config.inner_dim)
        self.position_embedding = nn.Embedding(1024, config.inner_dim)
        rope = CrossAttentionRoPE2D(
            num_views=config.num_views,
            grid=config.image_size // 16,
            prefix_tokens=5,
            query_tokens=config.future_tokens + config.num_arms,
            head_dim=config.head_dim,
            key_extras=config.num_arms,
        )
        for index, block in enumerate(self.model.transformer_blocks):
            if index % 2 == 0:
                block.attn1.set_processor(rope)
        self._rope = rope

    # Inputs are state [B,18]; output is per-arm condition tokens [B,2,1024].
    def _encode_state(self, state: torch.Tensor) -> torch.Tensor:
        """Encode two independent proprioceptive arm slots."""
        return self.state_encoder(state.reshape(state.shape[0], self.config.num_arms, -1))

    # Input is vision key length; output is a routed mask [Lq,Lk].
    def _route_mask(self, vision_tokens: int, device: torch.device) -> torch.Tensor:
        """Restrict each action query to its matching arm state token."""
        query_length = self.config.future_tokens + self.config.num_arms
        key_length = vision_tokens + self.config.num_arms
        mask = torch.ones(query_length, key_length, dtype=torch.bool, device=device)
        for arm in range(self.config.num_arms):
            other_arm = 1 - arm
            mask[self.config.future_tokens + arm, vision_tokens + other_arm] = False
        return mask

    # Inputs are vision [B,S,1024], noisy action [B,2,12], state [B,18], tau [B]; output is [B,2,12].
    def predict_velocity(
        self,
        vision: torch.Tensor,
        noisy_action: torch.Tensor,
        state: torch.Tensor,
        action_tau: torch.Tensor,
    ) -> torch.Tensor:
        """Predict AoE action-flow velocity at a supplied common timestep."""
        timestep = (action_tau * self.config.timestep_buckets).long().clamp_max(self.config.timestep_buckets - 1)
        action_tokens = self.action_encoder(noisy_action, timestep)
        positions = torch.arange(action_tokens.shape[1], device=vision.device)
        action_tokens = action_tokens + self.position_embedding(positions).unsqueeze(0)
        future = self.future_tokens.weight.unsqueeze(0).expand(vision.shape[0], -1, -1)
        hidden = torch.cat((future, action_tokens), dim=1)
        condition = torch.cat((vision, self._encode_state(state)), dim=1)
        mask = self._route_mask(vision.shape[1], vision.device).unsqueeze(0).expand(vision.shape[0], -1, -1)
        output = self.model(hidden, condition, timestep, mask)
        return self.action_decoder(output[:, -self.config.num_arms :])


class AoETeacherModel(nn.Module):
    def __init__(self, config: AoEArchitectureConfig | None = None):
        super().__init__()
        self.config = AoEArchitectureConfig() if config is None else config
        self.vision = DualDINO(self.config)
        self.expert = ActionExpert(self.config)

    # Inputs are images [B,3,H,W], state [B,18], noisy actions [B,2,12], tau [B]; output is [B,2,12].
    def predict_action_velocity(
        self,
        start_image: torch.Tensor,
        end_image: torch.Tensor,
        state: torch.Tensor,
        noisy_action: torch.Tensor,
        action_tau: torch.Tensor,
    ) -> torch.Tensor:
        """Encode the image pair and predict action velocity."""
        return self.expert.predict_velocity(self.vision(start_image, end_image), noisy_action, state, action_tau)

    # Inputs are images [B,3,H,W], state [B,18], noisy actions [B,2,12], tau [B]; output is [B,2,12].
    def forward(
        self,
        start_image: torch.Tensor,
        end_image: torch.Tensor,
        state: torch.Tensor,
        noisy_action: torch.Tensor,
        action_tau: torch.Tensor,
    ) -> torch.Tensor:
        """Expose the velocity path through the standard Module call for DDP."""
        return self.predict_action_velocity(start_image, end_image, state, noisy_action, action_tau)
