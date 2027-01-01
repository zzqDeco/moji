"""1D-Tile ResNet networks: FusedOracleActorCritic (shared trunk + Oracle side-branch), legacy Oracle, and Shared."""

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
from moji.features import (
    COMPACT_PUBLIC_CHANNELS,
    ORACLE_CHANNELS,
    ORACLE_EXTRA_CHANNELS,
    PUBLIC_CHANNELS,
    append_oracle_channels,
    extract_compact_public_features,
    extract_oracle_extra,
    extract_public_features,
    extract_round_header,
)

orthogonal = nn.initializers.orthogonal

FUSED_ACTOR_KEYS = ("PublicTrunk", "PolicyDense_0", "PolicyDense_1")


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


class _TileConvDenseParams(nn.Module):
    """Parameter holder matching `TileConv`'s original `Dense_0/{kernel,bias}` PyTree layout."""

    features: int
    param_dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, in_features: int) -> tuple[jax.Array, jax.Array]:
        kernel = self.param("kernel", orthogonal(2**0.5), (in_features, self.features), self.param_dtype)
        bias = self.param("bias", nn.initializers.zeros_init(), (self.features,), self.param_dtype)
        return kernel, bias


class TileConv(nn.Module):
    """Width-3 1D convolution along the 34 tile types via native XLA/cuDNN conv (zero 3x im2col expansion)."""

    channels: int
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x_dt = x.astype(self.dtype)
        c_in = x_dt.shape[-1]
        kernel, bias = _TileConvDenseParams(self.channels, name="Dense_0")(3 * c_in)
        w_conv = kernel.astype(self.dtype).reshape(3, c_in, self.channels)
        y = jax.lax.conv_general_dilated(
            x_dt,
            w_conv,
            window_strides=(1,),
            padding=((1, 1),),
            dimension_numbers=("NHC", "HIO", "NHC"),
        )
        return y + bias.astype(self.dtype)


class ResBlock(nn.Module):
    """Pre-norm residual block with batched mean+max squeeze-and-excitation channel attention."""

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
        stats = jnp.stack([y.mean(axis=1), y.max(axis=1)], axis=1)
        gate = nn.sigmoid(mlp(stats).sum(axis=1))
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


class OracleEncoder(nn.Module):
    """Lightweight side-branch encoding ONLY the 19 privileged hidden-information planes."""

    channels: int = 128
    blocks: int = 2
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        x = x.astype(self.dtype)
        x = TileConv(self.channels, self.dtype)(x)
        emb = self.param("oracle_tile_embedding", orthogonal(2**0.5), (34, self.channels))
        x = x + emb.astype(self.dtype)
        for _ in range(self.blocks):
            x = ResBlock(self.channels, self.dtype)(x)
        x = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
        x = nn.relu(TileConv(16, self.dtype)(x))
        return x.reshape(x.shape[0], -1).astype(jnp.float32)


class FusedPolicyNet(nn.Module):
    """Deployment/actor-only view matching the public policy submodules of FusedOracleActorCritic."""

    num_actions: int
    channels: int = 320
    blocks: int = 10
    dtype: DTypeLike = jnp.float32
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    @nn.compact
    def __call__(self, pub_x: jax.Array) -> jax.Array:
        h_pub = ResNetBackbone(channels=self.channels, blocks=self.blocks, dtype=self.dtype, name="PublicTrunk")(pub_x)
        p = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5), name="PolicyDense_0")(h_pub))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        return nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init, name="PolicyDense_1")(p)


class FusedOracleActorCritic(nn.Module):
    """Shared high-capacity public trunk + lightweight 19-channel Oracle critic branch with dropout.

    Policy logits depend strictly on `h_pub`. Value logits consume `[h_pub, h_oracle]`,
    where `oracle_extra` is dropped whole per-sample during SGD updates (`oracle_dropout`)
    so the shared public trunk is forced to infer opponent hands from public history.
    """

    num_actions: int
    num_bins: int = 193
    channels: int = 320
    blocks: int = 10
    oracle_channels: int = 128
    oracle_blocks: int = 2
    oracle_dropout: float = 0.25
    dtype: DTypeLike = jnp.bfloat16
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    @nn.compact
    def __call__(
        self,
        pub_x: jax.Array,
        oracle_extra: jax.Array,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        h_pub = ResNetBackbone(channels=self.channels, blocks=self.blocks, dtype=self.dtype, name="PublicTrunk")(pub_x)

        p = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5), name="PolicyDense_0")(h_pub))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init, name="PolicyDense_1")(p)

        if not deterministic and self.oracle_dropout > 0.0:
            drop_key = self.make_rng("dropout")
            keep = jax.random.bernoulli(
                drop_key,
                1.0 - self.oracle_dropout,
                (oracle_extra.shape[0], 1, 1),
            ).astype(oracle_extra.dtype)
            oracle_in = oracle_extra * keep
        else:
            oracle_in = oracle_extra

        h_oracle = OracleEncoder(
            channels=self.oracle_channels,
            blocks=self.oracle_blocks,
            dtype=self.dtype,
            name="OracleEncoder_0",
        )(oracle_in)
        v_in = jnp.concatenate([h_pub, h_oracle], axis=-1)
        v = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5), name="ValueDense_0")(v_in))
        value_logits = nn.Dense(self.num_bins, kernel_init=orthogonal(0.01), name="ValueDense_1")(v)
        return logits, value_logits


class PolicyNet(nn.Module):
    """Legacy standalone actor network mapping public (batch, 34, 889) features to action logits."""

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
    """Legacy standalone critic network mapping public or full oracle features to HL-Gauss value logits."""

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
    """Unified interface across resnet, hybrid_deltanet, and seq_transformer Actor-Critics."""

    arch: str
    critic_mode: str
    init_params: Callable[[jax.Array], Any]
    extract_actor_input: Callable[[dict[str, jax.Array], DTypeLike], Any]
    extract_train_inputs: Callable[[dict[str, jax.Array], DTypeLike], tuple[Any, Any]]
    apply_actor: Callable[[Any, Any], jax.Array]
    apply_both: Callable[[Any, Any, Any, jax.Array | None, bool], tuple[jax.Array, jax.Array]]
    extract_actor_params: Callable[[Any], Any]
    seq_handles: Any = None


def extract_fused_actor_params(full_params: Any) -> dict[str, Any]:
    """Slice strictly the public actor parameters out of a FusedOracleActorCritic PyTree."""
    inner = full_params["params"]
    return {"params": {k: inner[k] for k in FUSED_ACTOR_KEYS}}


def build_models(cfg: TrainConfig, num_actions: int, dtype: DTypeLike | None = None) -> ModelBundle:
    """Construct Flax model modules and adapter callables for a training config."""
    act_dtype = resolve_dtype(cfg.dtype) if dtype is None else dtype

    if cfg.arch == "hybrid_deltanet":
        if cfg.critic_mode == "oracle":
            raise ValueError(
                "critic_mode='oracle' (legacy dual-trunk) is only supported for arch='resnet'; "
                "use 'fused_oracle' or 'shared'"
            )
        from moji.deltanet import (
            MAX_ROUND_EVENTS,
            HybridDeltaNetActorCritic,
            HybridDeltaNetPolicyNet,
        )

        dn_ac = HybridDeltaNetActorCritic(
            num_actions=num_actions,
            num_bins=cfg.num_bins,
            critic_mode=cfg.critic_mode,
            channels=cfg.channels,
            blocks=cfg.blocks,
            deltanet_layers=cfg.deltanet_layers,
            deltanet_dim=cfg.deltanet_dim,
            deltanet_heads=cfg.deltanet_heads,
            deltanet_tile_dim=cfg.deltanet_tile_dim,
            oracle_channels=cfg.oracle_channels,
            oracle_blocks=cfg.oracle_blocks,
            oracle_dropout=cfg.oracle_dropout,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )
        dn_actor = HybridDeltaNetPolicyNet(
            num_actions=num_actions,
            channels=cfg.channels,
            blocks=cfg.blocks,
            deltanet_layers=cfg.deltanet_layers,
            deltanet_dim=cfg.deltanet_dim,
            deltanet_heads=cfg.deltanet_heads,
            deltanet_tile_dim=cfg.deltanet_tile_dim,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )

        def init_params(key: jax.Array) -> Any:
            dummy_in = {
                "tiles": jnp.zeros((1, 34, COMPACT_PUBLIC_CHANNELS), dtype=act_dtype),
                "action_history": jnp.full((1, 3, MAX_ROUND_EVENTS), -1, dtype=jnp.int8),
            }
            dummy_extra = jnp.zeros((1, 34, ORACLE_EXTRA_CHANNELS), dtype=act_dtype)
            return dn_ac.init(key, dummy_in, dummy_extra, deterministic=True)

        def extract_actor_input(obs_batch: dict[str, jax.Array], feat_dtype: DTypeLike) -> dict[str, jax.Array]:
            tiles = jax.vmap(lambda o: extract_compact_public_features(o, dtype=feat_dtype))(obs_batch)
            return {"tiles": tiles, "action_history": obs_batch["action_history"]}

        def extract_train_inputs(
            obs_batch: dict[str, jax.Array],
            feat_dtype: DTypeLike,
        ) -> tuple[dict[str, jax.Array], jax.Array]:
            actor_in = extract_actor_input(obs_batch, feat_dtype)
            if cfg.critic_mode == "fused_oracle":
                critic_in = jax.vmap(lambda o: extract_oracle_extra(o, dtype=feat_dtype))(obs_batch)
            else:
                critic_in = jnp.zeros((actor_in["tiles"].shape[0], 1), dtype=feat_dtype)
            return actor_in, critic_in

        def apply_actor(actor_params: Any, actor_in: Any) -> jax.Array:
            return dn_actor.apply(actor_params, actor_in)

        def apply_both(
            params: Any,
            actor_in: Any,
            critic_in: Any,
            drop_key: jax.Array | None,
            deterministic: bool,
        ) -> tuple[jax.Array, jax.Array]:
            if deterministic or cfg.critic_mode != "fused_oracle" or cfg.oracle_dropout <= 0.0:
                return dn_ac.apply(params, actor_in, critic_in, deterministic=True)
            assert drop_key is not None
            return dn_ac.apply(params, actor_in, critic_in, deterministic=False, rngs={"dropout": drop_key})

        return ModelBundle(
            arch="hybrid_deltanet",
            critic_mode=cfg.critic_mode,
            init_params=init_params,
            extract_actor_input=extract_actor_input,
            extract_train_inputs=extract_train_inputs,
            apply_actor=apply_actor,
            apply_both=apply_both,
            extract_actor_params=extract_fused_actor_params,
        )

    if cfg.arch == "seq_transformer":
        if cfg.critic_mode == "oracle":
            raise ValueError(
                "critic_mode='oracle' (legacy dual-trunk) is only supported for arch='resnet'; "
                "use 'fused_oracle' or 'shared'"
            )
        from moji.deltanet import MAX_ROUND_EVENTS
        from moji.transformer import (
            SeqTransformerActorCritic,
            SeqTransformerHandles,
            SeqTransformerPolicyNet,
        )

        tr_ac = SeqTransformerActorCritic(
            num_actions=num_actions,
            num_bins=cfg.num_bins,
            critic_mode=cfg.critic_mode,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            ffn_mult=cfg.ffn_mult,
            stem_channels=cfg.stem_channels,
            stem_blocks=cfg.stem_blocks,
            oracle_channels=cfg.oracle_channels,
            oracle_blocks=cfg.oracle_blocks,
            oracle_dropout=cfg.oracle_dropout,
            remat=cfg.seq_remat,
            tile_skip=cfg.tile_skip,
            tile_cross_attn=cfg.tile_cross_attn,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )
        tr_actor = SeqTransformerPolicyNet(
            num_actions=num_actions,
            d_model=cfg.d_model,
            num_layers=cfg.num_layers,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            ffn_mult=cfg.ffn_mult,
            stem_channels=cfg.stem_channels,
            stem_blocks=cfg.stem_blocks,
            tile_skip=cfg.tile_skip,
            tile_cross_attn=cfg.tile_cross_attn,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )

        def init_params(key: jax.Array) -> Any:
            dummy_in = {
                "tiles": jnp.zeros((1, 34, COMPACT_PUBLIC_CHANNELS), dtype=act_dtype),
                "action_history": jnp.full((1, 3, MAX_ROUND_EVENTS), -1, dtype=jnp.int8),
                "round_header": jnp.zeros((1, 6), dtype=jnp.int32),
                "seat_wind": jnp.zeros((1,), dtype=jnp.int32),
            }
            dummy_extra = jnp.zeros((1, 34, ORACLE_EXTRA_CHANNELS), dtype=act_dtype)
            return tr_ac.init(key, dummy_in, dummy_extra, deterministic=True)

        def extract_actor_input(obs_batch: dict[str, jax.Array], feat_dtype: DTypeLike) -> dict[str, jax.Array]:
            tiles = jax.vmap(lambda o: extract_compact_public_features(o, dtype=feat_dtype))(obs_batch)
            round_hdr = jax.vmap(extract_round_header)(obs_batch)
            return {
                "tiles": tiles,
                "action_history": obs_batch["action_history"],
                "round_header": round_hdr,
                "seat_wind": obs_batch["seat_wind"].astype(jnp.int32),
            }

        def extract_train_inputs(
            obs_batch: dict[str, jax.Array],
            feat_dtype: DTypeLike,
        ) -> tuple[dict[str, jax.Array], jax.Array]:
            actor_in = extract_actor_input(obs_batch, feat_dtype)
            if cfg.critic_mode == "fused_oracle":
                critic_in = jax.vmap(lambda o: extract_oracle_extra(o, dtype=feat_dtype))(obs_batch)
            else:
                critic_in = jnp.zeros((actor_in["tiles"].shape[0], 1), dtype=feat_dtype)
            return actor_in, critic_in

        def apply_actor(actor_params: Any, actor_in: Any) -> jax.Array:
            return tr_actor.apply(actor_params, actor_in)

        def apply_both(
            params: Any,
            actor_in: Any,
            critic_in: Any,
            drop_key: jax.Array | None,
            deterministic: bool,
        ) -> tuple[jax.Array, jax.Array]:
            if deterministic or cfg.critic_mode != "fused_oracle" or cfg.oracle_dropout <= 0.0:
                return tr_ac.apply(params, actor_in, critic_in, deterministic=True)
            assert drop_key is not None
            return tr_ac.apply(params, actor_in, critic_in, deterministic=False, rngs={"dropout": drop_key})

        def prefill_cache(
            params: Any,
            action_history: jax.Array,
            round_hdr: jax.Array,
            seat_wind: jax.Array,
        ) -> tuple[Any, jax.Array]:
            return tr_ac.apply(params, action_history, round_hdr, seat_wind, method=tr_ac.prefill_public_cache)

        def encode_decision_inputs(
            params: Any,
            tiles: jax.Array,
            oracle_extra: jax.Array,
        ) -> tuple[jax.Array, jax.Array]:
            return tr_ac.apply(params, tiles, oracle_extra, method=tr_ac.encode_decision_inputs)

        def step_cache_with_encoded(
            params: Any,
            kv_cache: Any,
            cache_len: jax.Array,
            has_new_ev: jax.Array,
            new_ev_act: jax.Array,
            new_ev_wind: jax.Array,
            new_ev_tsumo: jax.Array,
            round_hdr: jax.Array,
            q_tok: jax.Array,
            seat_wind: jax.Array,
            h_oracle: jax.Array,
        ) -> tuple[jax.Array, jax.Array, Any, jax.Array]:
            return tr_ac.apply(
                params,
                kv_cache,
                cache_len,
                has_new_ev,
                new_ev_act,
                new_ev_wind,
                new_ev_tsumo,
                round_hdr,
                q_tok,
                seat_wind,
                h_oracle,
                method=tr_ac.step_cache_with_encoded,
            )

        def step_cache_and_query(
            params: Any,
            kv_cache: Any,
            cache_len: jax.Array,
            has_new_ev: jax.Array,
            new_ev_act: jax.Array,
            new_ev_wind: jax.Array,
            new_ev_tsumo: jax.Array,
            round_hdr: jax.Array,
            tiles: jax.Array,
            seat_wind: jax.Array,
            oracle_extra: jax.Array,
        ) -> tuple[jax.Array, jax.Array, Any, jax.Array]:
            return tr_ac.apply(
                params,
                kv_cache,
                cache_len,
                has_new_ev,
                new_ev_act,
                new_ev_wind,
                new_ev_tsumo,
                round_hdr,
                tiles,
                seat_wind,
                oracle_extra,
                deterministic=True,
                method=tr_ac.step_cache_and_query,
            )

        def prefill_actor_cache(
            actor_params: Any,
            action_history: jax.Array,
            round_hdr: jax.Array,
            seat_wind: jax.Array,
        ) -> tuple[Any, jax.Array]:
            return tr_actor.apply(
                actor_params, action_history, round_hdr, seat_wind, method=tr_actor.prefill_public_cache
            )

        def encode_actor_query(actor_params: Any, tiles: jax.Array) -> jax.Array:
            return tr_actor.apply(actor_params, tiles, method=tr_actor.encode_query_token)

        def step_actor_cache_with_encoded(
            actor_params: Any,
            kv_cache: Any,
            cache_len: jax.Array,
            has_new_ev: jax.Array,
            new_ev_act: jax.Array,
            new_ev_wind: jax.Array,
            new_ev_tsumo: jax.Array,
            round_hdr: jax.Array,
            q_tok: jax.Array,
            seat_wind: jax.Array,
        ) -> tuple[jax.Array, Any, jax.Array]:
            return tr_actor.apply(
                actor_params,
                kv_cache,
                cache_len,
                has_new_ev,
                new_ev_act,
                new_ev_wind,
                new_ev_tsumo,
                round_hdr,
                q_tok,
                seat_wind,
                method=tr_actor.step_cache_with_encoded,
            )

        def step_actor_cache_and_query(
            actor_params: Any,
            kv_cache: Any,
            cache_len: jax.Array,
            has_new_ev: jax.Array,
            new_ev_act: jax.Array,
            new_ev_wind: jax.Array,
            new_ev_tsumo: jax.Array,
            round_hdr: jax.Array,
            tiles: jax.Array,
            seat_wind: jax.Array,
        ) -> tuple[jax.Array, Any, jax.Array]:
            return tr_actor.apply(
                actor_params,
                kv_cache,
                cache_len,
                has_new_ev,
                new_ev_act,
                new_ev_wind,
                new_ev_tsumo,
                round_hdr,
                tiles,
                seat_wind,
                method=tr_actor.step_cache_and_query,
            )

        def forward_packed_chunk(
            params: Any,
            tiles_chunk: jax.Array,
            packed: Any,
            oracle_extra_chunk: jax.Array,
            drop_key: jax.Array | None,
            deterministic: bool,
        ) -> tuple[jax.Array, jax.Array]:
            if deterministic or cfg.critic_mode != "fused_oracle" or cfg.oracle_dropout <= 0.0:
                return tr_ac.apply(
                    params,
                    tiles_chunk,
                    packed,
                    oracle_extra_chunk,
                    deterministic=True,
                    method=tr_ac.forward_packed_chunk,
                )
            assert drop_key is not None
            return tr_ac.apply(
                params,
                tiles_chunk,
                packed,
                oracle_extra_chunk,
                deterministic=False,
                rngs={"dropout": drop_key},
                method=tr_ac.forward_packed_chunk,
            )

        handles = SeqTransformerHandles(
            prefill_cache=prefill_cache,
            encode_decision_inputs=encode_decision_inputs,
            step_cache_with_encoded=step_cache_with_encoded,
            step_cache_and_query=step_cache_and_query,
            prefill_actor_cache=prefill_actor_cache,
            encode_actor_query=encode_actor_query,
            step_actor_cache_with_encoded=step_actor_cache_with_encoded,
            step_actor_cache_and_query=step_actor_cache_and_query,
            forward_packed_chunk=forward_packed_chunk,
        )

        return ModelBundle(
            arch="seq_transformer",
            critic_mode=cfg.critic_mode,
            init_params=init_params,
            extract_actor_input=extract_actor_input,
            extract_train_inputs=extract_train_inputs,
            apply_actor=apply_actor,
            apply_both=apply_both,
            extract_actor_params=extract_fused_actor_params,
            seq_handles=handles,
        )

    # Baseline architecture: arch == "resnet"
    def resnet_extract_actor(obs_batch: dict[str, jax.Array], feat_dtype: DTypeLike) -> jax.Array:
        return jax.vmap(lambda o: extract_public_features(o, dtype=feat_dtype))(obs_batch)

    if cfg.critic_mode == "fused_oracle":
        fused = FusedOracleActorCritic(
            num_actions=num_actions,
            num_bins=cfg.num_bins,
            channels=cfg.channels,
            blocks=cfg.blocks,
            oracle_channels=cfg.oracle_channels,
            oracle_blocks=cfg.oracle_blocks,
            oracle_dropout=cfg.oracle_dropout,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )
        actor_view = FusedPolicyNet(
            num_actions=num_actions,
            channels=cfg.channels,
            blocks=cfg.blocks,
            dtype=act_dtype,
            pass_bias=cfg.init_pass_bias,
            win_bias=cfg.init_win_bias,
            riichi_bias=cfg.init_riichi_bias,
        )

        def init_params(key: jax.Array) -> Any:
            dummy_pub = jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=act_dtype)
            dummy_extra = jnp.zeros((1, 34, ORACLE_EXTRA_CHANNELS), dtype=act_dtype)
            return fused.init(key, dummy_pub, dummy_extra, deterministic=True)

        def extract_train_inputs(
            obs_batch: dict[str, jax.Array],
            feat_dtype: DTypeLike,
        ) -> tuple[jax.Array, jax.Array]:
            pub_x = resnet_extract_actor(obs_batch, feat_dtype)
            critic_x = jax.vmap(lambda o: extract_oracle_extra(o, dtype=feat_dtype))(obs_batch)
            return pub_x, critic_x

        def apply_actor(actor_params: Any, pub_x: jax.Array) -> jax.Array:
            return actor_view.apply(actor_params, pub_x)

        def apply_both(
            params: Any,
            pub_x: jax.Array,
            critic_x: jax.Array,
            drop_key: jax.Array | None,
            deterministic: bool,
        ) -> tuple[jax.Array, jax.Array]:
            if deterministic or cfg.oracle_dropout <= 0.0:
                return fused.apply(params, pub_x, critic_x, deterministic=True)
            assert drop_key is not None
            return fused.apply(params, pub_x, critic_x, deterministic=False, rngs={"dropout": drop_key})

        return ModelBundle(
            arch="resnet",
            critic_mode="fused_oracle",
            init_params=init_params,
            extract_actor_input=resnet_extract_actor,
            extract_train_inputs=extract_train_inputs,
            apply_actor=apply_actor,
            apply_both=apply_both,
            extract_actor_params=extract_fused_actor_params,
        )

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
            dummy_pub = jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=act_dtype)
            dummy_oracle = jnp.zeros((1, 34, ORACLE_CHANNELS), dtype=act_dtype)
            return {
                "actor": actor.init(a_key, dummy_pub),
                "critic": critic.init(c_key, dummy_oracle),
            }

        def extract_train_inputs(
            obs_batch: dict[str, jax.Array],
            feat_dtype: DTypeLike,
        ) -> tuple[jax.Array, jax.Array]:
            pub_x = resnet_extract_actor(obs_batch, feat_dtype)
            critic_x = jax.vmap(lambda px, o: append_oracle_channels(px, o, dtype=feat_dtype))(pub_x, obs_batch)
            return pub_x, critic_x

        def apply_actor(actor_params: Any, pub_x: jax.Array) -> jax.Array:
            return actor.apply(actor_params, pub_x)

        def apply_both(
            params: Any,
            pub_x: jax.Array,
            critic_x: jax.Array,
            drop_key: jax.Array | None,
            deterministic: bool,
        ) -> tuple[jax.Array, jax.Array]:
            del drop_key, deterministic
            return actor.apply(params["actor"], pub_x), critic.apply(params["critic"], critic_x)

        def extract_actor_params(params: Any) -> Any:
            return params["actor"]

        return ModelBundle(
            arch="resnet",
            critic_mode="oracle",
            init_params=init_params,
            extract_actor_input=resnet_extract_actor,
            extract_train_inputs=extract_train_inputs,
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
        dummy_pub = jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=act_dtype)
        return shared.init(key, dummy_pub)

    def extract_train_inputs(
        obs_batch: dict[str, jax.Array],
        feat_dtype: DTypeLike,
    ) -> tuple[jax.Array, jax.Array]:
        pub_x = resnet_extract_actor(obs_batch, feat_dtype)
        return pub_x, pub_x

    def apply_actor(actor_params: Any, pub_x: jax.Array) -> jax.Array:
        return shared.apply(actor_params, pub_x)[0]

    def apply_both(
        params: Any,
        pub_x: jax.Array,
        critic_x: jax.Array,
        drop_key: jax.Array | None,
        deterministic: bool,
    ) -> tuple[jax.Array, jax.Array]:
        del critic_x, drop_key, deterministic
        return shared.apply(params, pub_x)

    def extract_actor_params(params: Any) -> Any:
        return params

    return ModelBundle(
        arch="resnet",
        critic_mode="shared",
        init_params=init_params,
        extract_actor_input=resnet_extract_actor,
        extract_train_inputs=extract_train_inputs,
        apply_actor=apply_actor,
        apply_both=apply_both,
        extract_actor_params=extract_actor_params,
    )
