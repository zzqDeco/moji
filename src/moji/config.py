"""Training configuration, presets, and validation helpers."""

from __future__ import annotations

from typing import Any, Literal, Sequence

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf
from pydantic import BaseModel, Field


class TrainConfig(BaseModel, extra="forbid"):
    # Environment & Objective
    env: Literal["red_4p", "no_red_4p"] = "red_4p"
    round_mode: Literal["single", "east", "half"] = "half"
    order_points: list[int] = Field(default_factory=lambda: [350, 50, -150, -250])
    objective: Literal["score_plus_uma", "placement_only"] = "score_plus_uma"
    placement_rewards: list[float] = Field(default_factory=lambda: [0.90, 0.45, 0.0, -1.35])
    reward_scale: float = 320.0

    # Architecture & Cold-Start Priors
    arch: Literal["resnet", "hybrid_deltanet", "seq_transformer"] = "resnet"
    critic_mode: Literal["fused_oracle", "oracle", "shared"] = "fused_oracle"
    channels: int = 256
    blocks: int = 9
    oracle_channels: int = 128
    oracle_blocks: int = 2
    oracle_dropout: float = 0.25
    # Route 2 (hybrid_deltanet): Chunkwise Gated DeltaNet + TileConv Hybrid
    deltanet_layers: int = 2
    deltanet_dim: int = 128
    deltanet_heads: int = 4
    deltanet_tile_dim: int = 64
    # Route 1 (seq_transformer): KV-Cached & 2D-Masked Causal Sequence Transformer
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 2
    ffn_mult: float = 2.6667
    stem_channels: int = 128
    stem_blocks: int = 3
    seq_chunk_len: int = 64
    seq_remat: bool = False
    tile_skip: bool = False
    tile_cross_attn: bool = False
    num_bins: int = 193
    value_min: float = -3.0
    value_max: float = 3.0
    dtype: Literal["auto", "bfloat16", "float32"] = "auto"
    init_pass_bias: float = 1.5
    init_win_bias: float = 2.0
    init_riichi_bias: float = 0.5

    # Historical Opponent Pool
    pool_fraction: float = 0.25
    pool_size: int = 16
    pool_snapshot_interval: int = 50
    pool_sampling: Literal["uniform", "linear"] = "uniform"

    # PPO & Optimization
    num_envs: int = 2048
    num_steps: int = 256
    minibatch_size: int = 2048
    microbatch_size: int | None = None
    ppo_epochs: int = 1
    num_updates: int = 6000
    switch_at: int = 5000
    lr: float = 2e-4
    lr_final: float = 2e-5
    max_grad_norm: float = 1.0
    ent_coef: float = 0.05
    ent_coef_final: float = 0.01
    ent_schedule: Literal["step", "linear"] = "step"
    clip_eps: float = 0.2
    gae_lambda: float = 0.5
    value_lambda: float = 0.8
    value_coef: float = 0.5

    # Run, Logging & Evaluation
    seed: int = 0
    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    log_interval: int = 10
    save_interval: int = 500
    rolling_save_interval: int = 10
    eval_interval: int = 200
    eval_seeds: int = 128


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {
        "num_envs": 8,
        "num_steps": 16,
        "minibatch_size": 32,
        "channels": 32,
        "blocks": 2,
        "oracle_channels": 16,
        "oracle_blocks": 1,
        "num_updates": 4,
        "switch_at": 3,
        "log_interval": 1,
        "save_interval": 2,
        "rolling_save_interval": 0,
        "eval_interval": 2,
        "eval_seeds": 2,
        "pool_snapshot_interval": 1,
        "dtype": "float32",
        "round_mode": "single",
        "order_points": [0, 0, 0, 0],
    },
    "smoke_deltanet": {
        "arch": "hybrid_deltanet",
        "num_envs": 8,
        "num_steps": 16,
        "minibatch_size": 32,
        "channels": 32,
        "blocks": 2,
        "deltanet_layers": 2,
        "deltanet_dim": 32,
        "deltanet_heads": 2,
        "deltanet_tile_dim": 16,
        "oracle_channels": 16,
        "oracle_blocks": 1,
        "num_updates": 4,
        "switch_at": 3,
        "log_interval": 1,
        "save_interval": 2,
        "rolling_save_interval": 0,
        "eval_interval": 2,
        "eval_seeds": 2,
        "pool_snapshot_interval": 1,
        "dtype": "float32",
        "round_mode": "single",
        "order_points": [0, 0, 0, 0],
    },
    "smoke_transformer": {
        "arch": "seq_transformer",
        "num_envs": 8,
        "num_steps": 16,
        "seq_chunk_len": 8,
        "minibatch_size": 32,
        "d_model": 64,
        "num_layers": 2,
        "num_heads": 4,
        "num_kv_heads": 2,
        "stem_channels": 32,
        "stem_blocks": 1,
        "oracle_channels": 16,
        "oracle_blocks": 1,
        "num_updates": 4,
        "switch_at": 3,
        "log_interval": 1,
        "save_interval": 2,
        "rolling_save_interval": 0,
        "eval_interval": 2,
        "eval_seeds": 2,
        "pool_snapshot_interval": 1,
        "dtype": "float32",
        "round_mode": "single",
        "order_points": [0, 0, 0, 0],
    },
    "stage1_single": {
        "round_mode": "single",
        "order_points": [0, 0, 0, 0],
        "num_envs": 2048,
        "num_steps": 128,
        "minibatch_size": 2048,
        "num_updates": 2000,
        "switch_at": 1500,
    },
    "single_gpu": {
        "round_mode": "half",
        "num_envs": 2048,
        "num_steps": 256,
        "minibatch_size": 2048,
        "ppo_epochs": 1,
        "num_updates": 6000,
        "switch_at": 5000,
    },
    "multi_gpu": {
        "round_mode": "half",
        "num_envs": 8192,
        "num_steps": 256,
        "minibatch_size": 8192,
        "ppo_epochs": 1,
        "num_updates": 6000,
        "switch_at": 5000,
    },
    "colab_g4": {
        "critic_mode": "fused_oracle",
        "oracle_dropout": 0.25,
        "round_mode": "half",
        "num_envs": 8192,
        "num_steps": 256,
        "minibatch_size": 4096,
        "microbatch_size": 2048,
        "ppo_epochs": 1,
        "channels": 320,
        "blocks": 10,
        "dtype": "bfloat16",
        "lr": 2.5e-4,
        "lr_final": 2.5e-5,
        "num_updates": 4000,
        "switch_at": 3200,
        "save_interval": 100,
        "eval_interval": 100,
        "eval_seeds": 256,
    },
    "colab_g4_deltanet": {
        "arch": "hybrid_deltanet",
        "critic_mode": "fused_oracle",
        "oracle_dropout": 0.25,
        "round_mode": "half",
        "num_envs": 8192,
        "num_steps": 256,
        "minibatch_size": 4096,
        "microbatch_size": 2048,
        "ppo_epochs": 1,
        "deltanet_layers": 2,
        "deltanet_dim": 256,
        "deltanet_heads": 8,
        "deltanet_tile_dim": 64,
        "channels": 288,
        "blocks": 8,
        "dtype": "bfloat16",
        "lr": 2.5e-4,
        "lr_final": 2.5e-5,
        "num_updates": 4000,
        "switch_at": 3200,
        "save_interval": 100,
        "eval_interval": 100,
        "eval_seeds": 256,
    },
    "colab_g4_transformer": {
        "arch": "seq_transformer",
        "critic_mode": "fused_oracle",
        "oracle_dropout": 0.25,
        "round_mode": "half",
        "num_envs": 8192,
        "num_steps": 256,
        "seq_chunk_len": 64,
        "seq_remat": False,
        "minibatch_size": 4096,
        "microbatch_size": 4096,
        "ppo_epochs": 1,
        "d_model": 256,
        "num_layers": 6,
        "num_heads": 8,
        "num_kv_heads": 2,
        "stem_channels": 128,
        "stem_blocks": 3,
        "dtype": "bfloat16",
        "lr": 2e-4,
        "lr_final": 2e-5,
        "num_updates": 4000,
        "switch_at": 3200,
        "save_interval": 100,
        "rolling_save_interval": 10,
        "eval_interval": 100,
        "eval_seeds": 256,
    },
    "colab_g4_transformer_v2": {
        "arch": "seq_transformer",
        "critic_mode": "fused_oracle",
        "oracle_dropout": 0.25,
        "round_mode": "half",
        "num_envs": 8192,
        "num_steps": 256,
        "seq_chunk_len": 64,
        "seq_remat": False,
        "tile_skip": True,
        "tile_cross_attn": True,
        "ent_schedule": "linear",
        "pool_sampling": "linear",
        "minibatch_size": 4096,
        "microbatch_size": 4096,
        "ppo_epochs": 1,
        "d_model": 256,
        "num_layers": 6,
        "num_heads": 8,
        "num_kv_heads": 2,
        "stem_channels": 192,
        "stem_blocks": 5,
        "dtype": "bfloat16",
        "lr": 3e-4,
        "lr_final": 3e-5,
        "ent_coef": 0.04,
        "ent_coef_final": 0.005,
        "num_updates": 4000,
        "switch_at": 3200,
        "save_interval": 100,
        "rolling_save_interval": 10,
        "eval_interval": 100,
        "eval_seeds": 256,
    },
    "colab_a100": {
        "round_mode": "half",
        "num_envs": 4096,
        "num_steps": 256,
        "minibatch_size": 4096,
        "microbatch_size": 2048,
        "ppo_epochs": 1,
        "channels": 256,
        "blocks": 9,
        "dtype": "bfloat16",
        "num_updates": 3000,
        "switch_at": 2400,
        "save_interval": 200,
        "eval_interval": 200,
        "eval_seeds": 128,
    },
    "colab_l4": {
        "round_mode": "half",
        "num_envs": 2048,
        "num_steps": 256,
        "minibatch_size": 2048,
        "ppo_epochs": 1,
        "channels": 256,
        "blocks": 9,
        "dtype": "bfloat16",
        "num_updates": 3000,
        "switch_at": 2400,
        "save_interval": 200,
        "eval_interval": 200,
        "eval_seeds": 128,
    },
    "colab_t4": {
        "round_mode": "half",
        "num_envs": 1024,
        "num_steps": 128,
        "minibatch_size": 1024,
        "ppo_epochs": 1,
        "channels": 192,
        "blocks": 6,
        "dtype": "float32",
        "num_updates": 3000,
        "switch_at": 2400,
        "save_interval": 200,
        "eval_interval": 200,
        "eval_seeds": 64,
    },
}


def resolve_dtype(dtype_name: Literal["auto", "bfloat16", "float32"]) -> jnp.dtype:
    """Resolve training activation dtype based on configuration and hardware backend."""
    if dtype_name == "bfloat16":
        return jnp.bfloat16
    if dtype_name == "float32":
        return jnp.float32
    return jnp.bfloat16 if jax.default_backend() in ("gpu", "tpu") else jnp.float32


def validate_for_devices(cfg: TrainConfig, num_devices: int) -> None:
    """Validate batching divisibility constraints across local JAX devices."""
    if num_devices < 1:
        raise ValueError(f"Expected at least 1 device, got {num_devices}")
    if len(cfg.order_points) != 4:
        raise ValueError(f"order_points must have length 4, got {cfg.order_points}")
    if len(cfg.placement_rewards) != 4:
        raise ValueError(f"placement_rewards must have length 4, got {cfg.placement_rewards}")
    if not (0.0 <= cfg.pool_fraction <= 1.0):
        raise ValueError(f"pool_fraction must be in [0, 1], got {cfg.pool_fraction}")
    if not (0.0 <= cfg.oracle_dropout < 1.0):
        raise ValueError(f"oracle_dropout must be in [0, 1), got {cfg.oracle_dropout}")
    if cfg.rolling_save_interval < 0:
        raise ValueError(f"rolling_save_interval must be >= 0, got {cfg.rolling_save_interval}")
    if cfg.arch in ("hybrid_deltanet", "seq_transformer") and cfg.critic_mode == "oracle":
        raise ValueError(
            "critic_mode='oracle' (legacy dual-trunk) is only supported for arch='resnet'; "
            "use 'fused_oracle' or 'shared'"
        )
    if cfg.arch == "hybrid_deltanet":
        if cfg.deltanet_layers < 1:
            raise ValueError(f"deltanet_layers must be >= 1, got {cfg.deltanet_layers}")
        if cfg.deltanet_heads < 1 or cfg.deltanet_dim % cfg.deltanet_heads != 0:
            raise ValueError(
                f"deltanet_dim ({cfg.deltanet_dim}) must be divisible by deltanet_heads ({cfg.deltanet_heads})"
            )
        if (cfg.deltanet_dim // cfg.deltanet_heads) < 8:
            raise ValueError(
                f"deltanet head_dim ({cfg.deltanet_dim // cfg.deltanet_heads}) must be >= 8"
            )
        if cfg.deltanet_tile_dim < 1:
            raise ValueError(f"deltanet_tile_dim must be >= 1, got {cfg.deltanet_tile_dim}")
    if cfg.arch == "seq_transformer":
        if cfg.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {cfg.num_layers}")
        if cfg.num_heads < 1 or cfg.d_model % cfg.num_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by num_heads ({cfg.num_heads})")
        if cfg.num_kv_heads < 1 or cfg.num_heads % cfg.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({cfg.num_heads}) must be divisible by num_kv_heads ({cfg.num_kv_heads})"
            )
        head_dim = cfg.d_model // cfg.num_heads
        if head_dim % 8 != 0:
            raise ValueError(f"Transformer head_dim ({head_dim}) must be divisible by 8 for 2D RoPE")
        if cfg.seq_chunk_len < 1:
            raise ValueError(f"seq_chunk_len must be >= 1, got {cfg.seq_chunk_len}")
        if cfg.num_steps % cfg.seq_chunk_len != 0:
            raise ValueError(
                f"num_steps ({cfg.num_steps}) must be divisible by seq_chunk_len ({cfg.seq_chunk_len})"
            )
    if cfg.num_envs % num_devices != 0:
        raise ValueError(f"num_envs ({cfg.num_envs}) must be divisible by num_devices ({num_devices})")
    if cfg.minibatch_size % num_devices != 0:
        raise ValueError(f"minibatch_size ({cfg.minibatch_size}) must be divisible by num_devices ({num_devices})")
    envs_per_device = cfg.num_envs // num_devices
    mb_per_device = cfg.minibatch_size // num_devices
    total_per_device = envs_per_device * cfg.num_steps
    if total_per_device % mb_per_device != 0:
        raise ValueError(
            f"Per-device rollout size ({envs_per_device} * {cfg.num_steps} = {total_per_device}) "
            f"must be divisible by per-device minibatch_size ({mb_per_device})"
        )
    if cfg.arch == "seq_transformer" and mb_per_device % cfg.seq_chunk_len != 0:
        raise ValueError(
            f"Per-device minibatch_size ({mb_per_device}) must be divisible by seq_chunk_len ({cfg.seq_chunk_len})"
        )
    if cfg.microbatch_size is not None:
        if cfg.microbatch_size < 1:
            raise ValueError(f"microbatch_size must be >= 1, got {cfg.microbatch_size}")
        if mb_per_device % cfg.microbatch_size != 0:
            raise ValueError(
                f"Per-device minibatch_size ({mb_per_device}) must be divisible by "
                f"microbatch_size ({cfg.microbatch_size})"
            )
        if envs_per_device % cfg.microbatch_size != 0:
            raise ValueError(
                f"Per-device num_envs ({envs_per_device}) must be divisible by "
                f"microbatch_size ({cfg.microbatch_size})"
            )
        if cfg.arch == "seq_transformer" and cfg.microbatch_size % cfg.seq_chunk_len != 0:
            raise ValueError(
                f"microbatch_size ({cfg.microbatch_size}) must be divisible by seq_chunk_len ({cfg.seq_chunk_len})"
            )


def build_config(preset: str | None = None, overrides: dict[str, Any] | None = None) -> TrainConfig:
    """Build a TrainConfig from an optional preset and explicit overrides."""
    merged: dict[str, Any] = {}
    if preset is not None:
        if preset not in PRESETS:
            available = ", ".join(sorted(PRESETS))
            raise ValueError(f"Unknown preset {preset!r}. Available presets: {available}")
        merged.update(PRESETS[preset])
    if overrides:
        merged.update(overrides)
    return TrainConfig(**merged)


def load_config_from_cli(argv: Sequence[str] | None = None) -> TrainConfig:
    """Parse OmegaConf-style CLI args (supports optional preset=NAME) into TrainConfig."""
    cli = OmegaConf.from_cli(list(argv) if argv is not None else None)
    raw = OmegaConf.to_object(cli)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected key=value CLI arguments, got {type(raw).__name__}")
    preset = raw.pop("preset", None)
    return build_config(preset=preset, overrides=raw)
