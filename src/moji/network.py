"""1D-Tile ResNet with channel attention, PolicyNet, ValueNet, and SharedActorCritic."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
from mahjax import Action

from moji.config import TrainConfig, resolve_dtype
from moji.features import ORACLE_CHANNELS, PUBLIC_CHANNELS

orthogonal = nn.initializers.orthogonal


def make_policy_bias_init(
    num_actions: int,
    pass_bias: float = 0.0,
    win_bias: float = 0.0,
    riichi_bias: float = 0.0,
) -> Callable[[jax.Array, tuple[int, ...], DTypeLike], jax.Array]:
    """Create a bias initializer that counters pure-RL cold-start no-yaku deadlock."""

    def init_fn(key: jax.Array, shape: tuple[int, ...], dtype: DTypeLike = jnp.float32) -> jax.Array:
        del key
        bias = jnp.zeros(shape, dtype=dtype)
        if shape == (num_actions,):
            if Action.PASS < num_actions:
                bias = bias.at[Action.PASS].set(jnp.asarray(pass_bias, dtype=dtype))
            if Action.TSUMO < num_actions:
                bias = bias.at[Action.TSUMO].set(jnp.asarray(win_bias, dtype=dtype))
            if Action.RON < num_actions:
                bias = bias.at[Action.RON].set(jnp.asarray(win_bias, dtype=dtype))
            if Action.RIICHI < num_actions:
                bias = bias.at[Action.RIICHI].set(jnp.asarray(riichi_bias, dtype=dtype))
        return bias

    return init_fn


class TileConv(nn.Module):
    """Width-3 convolution along the 34 tile types, implemented as a dense projection."""

    channels: int
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = jnp.pad(x, ((0, 0), (1, 1), (0, 0)))
        x = jnp.concatenate([x[:, :-2], x[:, 1:-1], x[:, 2:]], axis=-1)
        return nn.Dense(self.channels, kernel_init=orthogonal(2**0.5), dtype=self.dtype)(x)


class ResBlock(nn.Module):
    """Pre-norm residual block with mean+max squeeze-and-excitation channel attention."""

    channels: int
    dtype: DTypeLike

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        y = x
        for _ in range(2):
            y = nn.relu(nn.LayerNorm(dtype=self.dtype)(y))
            y = TileConv(self.channels, self.dtype)(y)
        dense = partial(nn.Dense, dtype=self.dtype)
        hidden = max(1, self.channels // 16)
        mlp = nn.Sequential([dense(hidden), nn.relu, dense(self.channels)])
        gate = nn.sigmoid(mlp(y.mean(axis=1)) + mlp(y.max(axis=1)))
        return x + y * gate[:, None]


class ResNetBackbone(nn.Module):
    """Shared backbone operating on (batch, 34, channels) tile-plane tensors."""

    channels: int = 256
    blocks: int = 9
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = x.astype(self.dtype)
        x = TileConv(self.channels, self.dtype)(x)
        emb = self.param("tile_embedding", orthogonal(2**0.5), (34, self.channels))
        x = x + emb.astype(self.dtype)
        for _ in range(self.blocks):
            x = ResBlock(self.channels, self.dtype)(x)
        x = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
        x = nn.relu(TileConv(32, self.dtype)(x))
        return x.reshape(x.shape[0], -1).astype(jnp.float32)


class PolicyNet(nn.Module):
    """Actor network mapping public (batch, 34, 889) features to action logits."""

    num_actions: int
    channels: int = 256
    blocks: int = 9
    dtype: DTypeLike = jnp.bfloat16
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        h = ResNetBackbone(channels=self.channels, blocks=self.blocks, dtype=self.dtype)(x)
        h = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5))(h))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        return nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init)(h)


class ValueNet(nn.Module):
    """Critic network mapping public or oracle features to HL-Gauss value logits."""

    num_bins: int = 193
    channels: int = 256
    blocks: int = 9
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        h = ResNetBackbone(channels=self.channels, blocks=self.blocks, dtype=self.dtype)(x)
        h = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5))(h))
        return nn.Dense(self.num_bins, kernel_init=orthogonal(0.01))(h)


class SharedActorCritic(nn.Module):
    """Shared-backbone Actor-Critic matching Mahjax baseline parameter structure."""

    num_actions: int
    num_bins: int = 193
    channels: int = 256
    blocks: int = 9
    dtype: DTypeLike = jnp.bfloat16
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    @nn.compact
    def __call__(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        h = ResNetBackbone(channels=self.channels, blocks=self.blocks, dtype=self.dtype, name="ResNet_0")(x)

        p = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5))(h))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init)(p)

        v = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5))(h))
        value_logits = nn.Dense(self.num_bins, kernel_init=orthogonal(0.01))(v)
        return logits, value_logits


@dataclass(frozen=True)
class ModelBundle:
    """Unified interface for oracle (separate Actor/Critic) and shared Actor-Critic."""

    critic_mode: str
    init_params: Callable[[jax.Array], Any]
    apply_actor: Callable[[Any, jax.Array], jax.Array]
    apply_both: Callable[[Any, jax.Array, jax.Array], tuple[jax.Array, jax.Array]]
    extract_actor_params: Callable[[Any], Any]


def build_models(cfg: TrainConfig, num_actions: int, dtype: DTypeLike | None = None) -> ModelBundle:
    """Construct Flax model modules and adapter callables for a training config."""
    act_dtype = resolve_dtype(cfg.dtype) if dtype is None else dtype

    if cfg.critic_mode == "oracle":
        actor = PolicyNet(
            num_actions=num_actions,
            channels=cfg.channels,
            blocks=cfg.blocks,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )
        critic = ValueNet(
            num_bins=cfg.num_bins,
            channels=cfg.channels,
            blocks=cfg.blocks,
            dtype=act_dtype,
        )

        def init_params(key: jax.Array) -> dict[str, Any]:
            a_key, c_key = jax.random.split(key)
            dummy_pub = jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=jnp.float32)
            dummy_oracle = jnp.zeros((1, 34, ORACLE_CHANNELS), dtype=jnp.float32)
            return {
                "actor": actor.init(a_key, dummy_pub),
                "critic": critic.init(c_key, dummy_oracle),
            }

        def apply_actor(actor_params: Any, pub_x: jax.Array) -> jax.Array:
            return actor.apply(actor_params, pub_x)

        def apply_both(params: Any, pub_x: jax.Array, critic_x: jax.Array) -> tuple[jax.Array, jax.Array]:
            return actor.apply(params["actor"], pub_x), critic.apply(params["critic"], critic_x)

        def extract_actor_params(params: Any) -> Any:
            return params["actor"]

        return ModelBundle(
            critic_mode="oracle",
            init_params=init_params,
            apply_actor=apply_actor,
            apply_both=apply_both,
            extract_actor_params=extract_actor_params,
        )

    shared = SharedActorCritic(
        num_actions=num_actions,
        num_bins=cfg.num_bins,
        channels=cfg.channels,
        blocks=cfg.blocks,
        dtype=act_dtype,
        pass_bias=cfg.init_pass_bias,
        win_bias=cfg.init_win_bias,
        riichi_bias=cfg.init_riichi_bias,
    )

    def init_params(key: jax.Array) -> Any:
        dummy_pub = jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=jnp.float32)
        return shared.init(key, dummy_pub)

    def apply_actor(actor_params: Any, pub_x: jax.Array) -> jax.Array:
        return shared.apply(actor_params, pub_x)[0]

    def apply_both(params: Any, pub_x: jax.Array, critic_x: jax.Array) -> tuple[jax.Array, jax.Array]:
        del critic_x
        return shared.apply(params, pub_x)

    def extract_actor_params(params: Any) -> Any:
        return params

    return ModelBundle(
        critic_mode="shared",
        init_params=init_params,
        apply_actor=apply_actor,
        apply_both=apply_both,
        extract_actor_params=extract_actor_params,
    )
