"""Route 1: Modern LLM Causal Sequence Transformer (GQA + QK-RMSNorm + 2D Wind-Cyclic RoPE + SwiGLU).

Supports three mathematically identical execution paths sharing the exact same weights:
  1. Incremental KV-Cached Rollout (`prefill_public_cache` + `step_cache_and_query`):
     O(1) event append and O(1) private query per environment step.
  2. Episode/Chunk-Packed 2D-Masked Causal Prefill (`build_packed_round_sequence` + `forward_packed_chunk`):
     Processes C decisions in one parallel forward+backward pass with zero hidden-info leakage.
  3. Stateless Single-Observation Inference (`__call__`):
     Reconstructs the round's objective-wind event sequence from a single `obs` dict for `moji-eval` / `moji-ui`.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp

# Import Mahjax at module level so its caches never capture JAX tracers.
import mahjax  # noqa: F401
from jax.typing import DTypeLike

from moji.deltanet import (
    MAX_ROUND_EVENTS,
    LinearWeight,
    OneHotEmbed,
    RMSNorm,
    SwiGLUFFN,
    fused_one_hot_embed,
)
from moji.network import (
    OracleEncoder,
    ResBlock,
    TileConv,
    make_policy_bias_init,
    orthogonal,
)

# Exact 4th-roots-of-unity tables for harmonics k = 1 (pi/2), 2 (pi), 3 (3*pi/2).
# Rows correspond to round wind w in {0: East, 1: South, 2: West, 3: North}.
_WIND_HARMONIC_COS = jnp.array(
    [
        [1.0, 1.0, 1.0],
        [0.0, -1.0, 0.0],
        [-1.0, 1.0, -1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=jnp.float32,
)
_WIND_HARMONIC_SIN = jnp.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, -1.0],
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 1.0],
    ],
    dtype=jnp.float32,
)


RopeCache = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def precompute_2d_rope(tau: jax.Array, wind: jax.Array, head_dim: int) -> RopeCache:
    """Precompute float32 `(cos_t, sin_t, cos_w, sin_w)` tables once across all layers."""
    if head_dim % 8 != 0:
        raise ValueError(f"apply_2d_rope requires head_dim % 8 == 0, got {head_dim}")
    d_time = (head_dim // 4) * 3
    d_wind = head_dim - d_time
    half_t = d_time // 2
    half_w = d_wind // 2

    inv_freq = 1.0 / (10000.0 ** (jnp.arange(half_t, dtype=jnp.float32) * (2.0 / d_time)))
    angles = tau.astype(jnp.float32)[..., None] * inv_freq[None, None, :]  # (B, L, half_t)
    cos_t = jnp.cos(angles)[:, :, None, :]
    sin_t = jnp.sin(angles)[:, :, None, :]

    harm_idx = jnp.arange(half_w, dtype=jnp.int32) % 3
    cos_table = _WIND_HARMONIC_COS[:, harm_idx]  # (4, half_w)
    sin_table = _WIND_HARMONIC_SIN[:, harm_idx]  # (4, half_w)
    w_idx = jnp.mod(wind.astype(jnp.int32), 4)  # (B, L)
    cos_w = cos_table[w_idx][:, :, None, :]
    sin_w = sin_table[w_idx][:, :, None, :]
    return cos_t, sin_t, cos_w, sin_w


def apply_precomputed_2d_rope(x: jax.Array, rope: RopeCache) -> jax.Array:
    """Apply precomputed 2D `(Temporal, Mod-4 Cyclic Wind)` RoPE to `(B, L, H, D)`."""
    cos_t, sin_t, cos_w, sin_w = rope
    half_t = cos_t.shape[-1]
    d_time = half_t * 2
    half_w = cos_w.shape[-1]

    x_f32 = x.astype(jnp.float32)
    xt0, xt1 = x_f32[..., :half_t], x_f32[..., half_t:d_time]
    rot_t = jnp.concatenate([xt0 * cos_t - xt1 * sin_t, xt0 * sin_t + xt1 * cos_t], axis=-1)

    xw0, xw1 = x_f32[..., d_time : d_time + half_w], x_f32[..., d_time + half_w :]
    rot_w = jnp.concatenate([xw0 * cos_w - xw1 * sin_w, xw0 * sin_w + xw1 * cos_w], axis=-1)
    return jnp.concatenate([rot_t, rot_w], axis=-1).astype(x.dtype)


def apply_2d_rope(x: jax.Array, tau: jax.Array, wind: jax.Array) -> jax.Array:
    """Apply 2D `(Temporal, Mod-4 Cyclic Wind)` RoPE to `(B, L, H, D)` with `D % 8 == 0`.

    Splits `D` into:
      - `d_time = (D // 4) * 3`: standard temporal RoPE over event position `tau`.
      - `d_wind = D - d_time`: exact period-4 cyclic rotation over round wind `w in {0..3}`
        using `{-1, 0, +1}` tables so `R(w_q)^T R(w_e) == R((w_e - w_q) mod 4)` with 0 ULPs.
    """
    return apply_precomputed_2d_rope(x, precompute_2d_rope(tau, wind, x.shape[-1]))


class PackedRoundSequence(NamedTuple):
    """Static-shape packed public events + 2D causal public/private mask for a C-step chunk."""

    ev_act: jax.Array  # (E,) int32
    ev_wind: jax.Array  # (E,) int32
    ev_tsumo: jax.Array  # (E,) int32
    ev_hdr: jax.Array  # (E, 6) int32
    all_tau: jax.Array  # (S,) int32
    all_wind: jax.Array  # (S,) int32
    attn_mask: jax.Array  # (1, S, S) bool


MAX_PREFIX_EVENTS = 128  # Legal 4p Riichi rounds never exceed ~99 events; packs C=64 into exact S=256.
MAX_CACHE_EVENTS = 128  # Matches MAX_PREFIX_EVENTS; power-of-2 aligned for coalesced KV-cache rollout.

LayerKV = tuple[jax.Array, jax.Array]
KVCache = tuple[LayerKV, ...]


def packed_seq_lengths(chunk_len: int) -> tuple[int, int]:
    """Return `(num_event_slots E, padded_total_len S)` for a `chunk_len`-step chunk."""
    num_events = MAX_PREFIX_EVENTS + chunk_len - 1
    raw_s = num_events + chunk_len
    padded_s = ((raw_s + 15) // 16) * 16
    return num_events, padded_s


def build_packed_round_sequence(
    action_history: jax.Array,
    round_hdr: jax.Array,
    seat_wind: jax.Array,
    chunk_new_round: jax.Array,
) -> PackedRoundSequence:
    """Build exact static-shape packed events and 2D causal public/private mask for one C-step chunk.

    Args:
      action_history: `(C, 3, 200)` int8 relative-seat round action histories.
      round_hdr: `(C, 6)` int32 strictly round-invariant table header scalars.
      seat_wind: `(C,)` int32 acting player's round wind `{0:E, 1:S, 2:W, 3:N}`.
      chunk_new_round: `(C,)` bool marking kyoku boundaries inside the chunk (`[0]` forced False).
    """
    chunk_len = action_history.shape[0]
    num_events, padded_s = packed_seq_lengths(chunk_len)
    pad_tail = padded_s - (num_events + chunk_len)

    chunk_new_round = chunk_new_round.astype(jnp.bool_).at[0].set(False)
    seat_wind_i32 = seat_wind.astype(jnp.int32)
    round_step = (action_history[:, 1, :] >= 0).sum(axis=-1).astype(jnp.int32)  # (C,)
    seg_id = jnp.cumsum(chunk_new_round.astype(jnp.int32))  # (C,)

    # 1. Dynamic latest-128 prefix public events from step k=0 (exact for all round_step[0] <= 128).
    pre_start = jnp.maximum(round_step[0] - MAX_PREFIX_EVENTS, jnp.int32(0))
    pre_idx = pre_start + jnp.arange(MAX_PREFIX_EVENTS, dtype=jnp.int32)
    pre_safe = jnp.minimum(pre_idx, MAX_ROUND_EVENTS - 1)
    pre_valid = pre_idx < round_step[0]
    pre_seg = jnp.zeros((MAX_PREFIX_EVENTS,), dtype=jnp.int32)
    pre_tau = pre_idx
    pre_wind = jnp.mod(action_history[0, 0, pre_safe].astype(jnp.int32) + seat_wind_i32[0], 4)
    pre_act = jnp.where(pre_valid, action_history[0, 1, pre_safe].astype(jnp.int32), jnp.int32(-1))
    pre_tsumo = jnp.where(pre_valid, action_history[0, 2, pre_safe].astype(jnp.int32), jnp.int32(-1))
    pre_hdr = jnp.broadcast_to(round_hdr[0][None, :], (MAX_PREFIX_EVENTS, 6))

    # 2. Newly emitted events for k = 1 .. C-1 (at most 1 per env.step).
    if chunk_len > 1:
        k_idx = jnp.arange(1, chunk_len, dtype=jnp.int32)
        new_valid = (~chunk_new_round[1:]) & (round_step[1:] > round_step[:-1])
        new_tau = jnp.maximum(round_step[1:] - 1, jnp.int32(0))
        new_seg = seg_id[1:]
        new_rel_p = action_history[k_idx, 0, new_tau].astype(jnp.int32)
        new_wind = jnp.mod(new_rel_p + seat_wind_i32[1:], 4)
        new_act = jnp.where(new_valid, action_history[k_idx, 1, new_tau].astype(jnp.int32), jnp.int32(-1))
        new_tsumo = jnp.where(new_valid, action_history[k_idx, 2, new_tau].astype(jnp.int32), jnp.int32(-1))
        new_hdr = round_hdr[1:]

        ev_valid = jnp.concatenate([pre_valid, new_valid], axis=0)
        ev_seg = jnp.concatenate([pre_seg, new_seg], axis=0)
        ev_tau = jnp.concatenate([pre_tau, new_tau], axis=0)
        ev_wind = jnp.concatenate([pre_wind, new_wind], axis=0)
        ev_act = jnp.concatenate([pre_act, new_act], axis=0)
        ev_tsumo = jnp.concatenate([pre_tsumo, new_tsumo], axis=0)
        ev_hdr = jnp.concatenate([pre_hdr, new_hdr], axis=0)
    else:
        ev_valid = pre_valid
        ev_seg = pre_seg
        ev_tau = pre_tau
        ev_wind = pre_wind
        ev_act = pre_act
        ev_tsumo = pre_tsumo
        ev_hdr = pre_hdr

    # 3. Concatenate event + decision + alignment pad coordinates.
    q_seg = seg_id
    q_tau = round_step
    q_wind = seat_wind_i32

    if pad_tail > 0:
        z_pad = jnp.zeros((pad_tail,), dtype=jnp.int32)
        all_tau = jnp.concatenate([ev_tau, q_tau, z_pad], axis=0)
        all_wind = jnp.concatenate([ev_wind, q_wind, z_pad], axis=0)
    else:
        all_tau = jnp.concatenate([ev_tau, q_tau], axis=0)
        all_wind = jnp.concatenate([ev_wind, q_wind], axis=0)

    # 4. Exact 2D structured causal public/private attention mask (S, S).
    # Event rows (E, E): valid public events attend causally to earlier/same events in same segment.
    ev_to_ev = (
        ev_valid[:, None]
        & ev_valid[None, :]
        & (ev_seg[:, None] == ev_seg[None, :])
        & (ev_tau[None, :] <= ev_tau[:, None])
    )
    # Decision rows (C, E): each decision query attends ONLY to strictly prior valid public events in same segment.
    q_to_ev = (
        ev_valid[None, :]
        & (q_seg[:, None] == ev_seg[None, :])
        & (ev_tau[None, :] < q_tau[:, None])
    )

    mask = jnp.eye(padded_s, dtype=jnp.bool_)
    mask = mask.at[:num_events, :num_events].set(ev_to_ev | jnp.eye(num_events, dtype=jnp.bool_))
    mask = mask.at[num_events : num_events + chunk_len, :num_events].set(q_to_ev)

    return PackedRoundSequence(
        ev_act=ev_act,
        ev_wind=ev_wind,
        ev_tsumo=ev_tsumo,
        ev_hdr=ev_hdr,
        all_tau=all_tau,
        all_wind=all_wind,
        attn_mask=mask[None, :, :],  # (1, S, S)
    )


class PublicEventEmbedder(nn.Module):
    """Pointwise embedder mapping strictly round-invariant public table events to `d_model`."""

    d_model: int
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(
        self,
        ev_act: jax.Array,
        ev_wind: jax.Array,
        ev_tsumo: jax.Array,
        round_hdr: jax.Array,
    ) -> jax.Array:
        act = ev_act.astype(jnp.int32)
        wind = jnp.clip(ev_wind.astype(jnp.int32), 0, 3)
        tsumo = jnp.clip(ev_tsumo.astype(jnp.int32) + 1, 0, 2)
        valid = act >= 0

        act_idx = jnp.where(valid, jnp.clip(act, 0, 86), 87)
        is_discard = (act >= 0) & (act <= 36)
        is_self_kan = (act >= 37) & (act <= 70)
        discard_tile = jnp.where(act >= 34, 9 * (act - 34) + 4, act)
        tile_idx = jnp.where(
            is_discard,
            jnp.clip(discard_tile, 0, 33),
            jnp.where(is_self_kan, jnp.clip(act - 37, 0, 33), 34),
        )
        is_suit = tile_idx < 27
        suit_idx = jnp.where(is_suit, tile_idx // 9, jnp.where(tile_idx < 31, 3, jnp.where(tile_idx < 34, 4, 5)))
        rank_idx = jnp.where(is_suit, tile_idx % 9, 9)

        dora0_type_p1 = jnp.clip(round_hdr[..., 5].astype(jnp.int32), 0, 34)
        is_red = ((act >= 34) & (act <= 36)).astype(self.dtype)[..., None]
        is_dora0 = ((tile_idx < 34) & ((tile_idx + 1) == dora0_type_p1)).astype(self.dtype)[..., None]
        is_term_honor = ((tile_idx < 34) & (~is_suit | (rank_idx == 0) | (rank_idx == 8))).astype(self.dtype)[..., None]

        round_norm = (round_hdr[..., 0].astype(self.dtype) / 11.0)[..., None]
        limit_norm = (round_hdr[..., 1].astype(self.dtype) / 11.0)[..., None]
        honba_norm = (jnp.minimum(round_hdr[..., 2], 10).astype(self.dtype) / 10.0)[..., None]
        prev_wind_oh = jax.nn.one_hot(jnp.clip(round_hdr[..., 3].astype(jnp.int32), 0, 2), 3, dtype=self.dtype)
        meta_feats = jnp.concatenate(
            [round_norm, limit_norm, honba_norm, prev_wind_oh, is_red, is_dora0, is_term_honor],
            axis=-1,
        )

        h = fused_one_hot_embed(
            [
                OneHotEmbed(88, self.d_model, dtype=self.dtype, name="act_embed")(act_idx),
                OneHotEmbed(35, self.d_model, dtype=self.dtype, name="tile_embed")(tile_idx),
                OneHotEmbed(6, self.d_model, dtype=self.dtype, name="suit_embed")(suit_idx),
                OneHotEmbed(10, self.d_model, dtype=self.dtype, name="rank_embed")(rank_idx),
                OneHotEmbed(4, self.d_model, dtype=self.dtype, name="wind_embed")(wind),
                OneHotEmbed(3, self.d_model, dtype=self.dtype, name="tsumo_embed")(tsumo),
                OneHotEmbed(35, self.d_model, dtype=self.dtype, name="dora0_embed")(dora0_type_p1),
            ]
        ) + nn.Dense(self.d_model, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="meta_proj")(
            meta_feats
        )
        h = RMSNorm(dtype=self.dtype, name="out_norm")(h)
        return nn.Dense(self.d_model, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="out_proj")(h)


class CompactTileStem(nn.Module):
    """Width-3 TileConv stem projecting `(B, 34, 313)` into `q_tok` and optional per-tile features."""

    stem_channels: int = 128
    stem_blocks: int = 3
    d_model: int = 256
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(
        self,
        tiles: jax.Array,
        return_tile_feats: bool = False,
    ) -> jax.Array | tuple[jax.Array, jax.Array, jax.Array]:
        x = tiles.astype(self.dtype)
        x = TileConv(self.stem_channels, self.dtype)(x)
        emb = self.param("tile_embedding", orthogonal(2**0.5), (34, self.stem_channels))
        x = x + emb.astype(self.dtype)
        for _ in range(self.stem_blocks):
            x = ResBlock(self.stem_channels, self.dtype)(x)
        h_stem = nn.relu(nn.LayerNorm(dtype=self.dtype)(x))
        tile_out = nn.relu(TileConv(16, self.dtype)(h_stem))
        flat = tile_out.reshape(tile_out.shape[0], -1)
        out = nn.Dense(self.d_model, kernel_init=orthogonal(1.0), dtype=self.dtype, name="query_proj")(flat)
        q_tok = RMSNorm(dtype=self.dtype, name="query_norm")(out)
        if return_tile_feats:
            return q_tok, flat, h_stem
        return q_tok


class TileHistoryCrossReadout(nn.Module):
    """Per-tile 2D-RoPE cross-attention readout over top-layer public event KVs with Attention Sink."""

    num_kv_heads: int
    head_dim: int
    out_per_tile: int = 16
    dtype: DTypeLike = jnp.bfloat16

    def setup(self) -> None:
        self.q_proj = nn.Dense(
            self.num_kv_heads * self.head_dim,
            use_bias=False,
            kernel_init=orthogonal(1.0),
            dtype=self.dtype,
        )
        self.q_norm = RMSNorm(dtype=self.dtype)
        self.k_sink = self.param(
            "k_sink",
            nn.initializers.normal(0.02),
            (self.num_kv_heads, self.head_dim),
        )
        self.out_proj = nn.Dense(
            self.out_per_tile,
            use_bias=False,
            kernel_init=orthogonal(1.0),
            dtype=self.dtype,
        )
        self.out_norm = nn.LayerNorm(dtype=self.dtype)

    def project_tile_queries(self, h_stem: jax.Array) -> jax.Array:
        """Project `(..., 34, stem_channels)` into QK-RMSNormed `(..., 34, num_kv_heads, head_dim)`."""
        *lead, num_tiles, _ = h_stem.shape
        q_raw = self.q_proj(h_stem.astype(self.dtype)).reshape(*lead, num_tiles, self.num_kv_heads, self.head_dim)
        return self.q_norm(q_raw)

    def attend_projected(
        self,
        q_tiles_normed: jax.Array,
        tau_q: jax.Array,
        wind_q: jax.Array,
        k_ev: jax.Array,
        v_ev: jax.Array,
        q_to_ev_mask: jax.Array,
    ) -> jax.Array:
        """Attend `(B, C, 34, G, D)` tile queries against `(B, G, E, D)` public event KVs.

        Uses a learnable always-valid Attention Sink (`k_sink`, `v_sink = 0`) so tiles with no
        matching river events — including `round_step == 0` — attend cleanly to zero with exact
        3-way equivalence across rollout, packed prefill, and stateless eval.
        """
        bsz, c_len, num_tiles, _, _ = q_tiles_normed.shape
        q_len = c_len * num_tiles

        cos_t, sin_t, cos_w, sin_w = precompute_2d_rope(tau_q, wind_q, self.head_dim)
        rope_5d = (cos_t[:, :, None], sin_t[:, :, None], cos_w[:, :, None], sin_w[:, :, None])
        q_rot = apply_precomputed_2d_rope(q_tiles_normed, rope_5d)
        q_hf = jnp.swapaxes(q_rot.reshape(bsz, q_len, self.num_kv_heads, self.head_dim), 1, 2)  # (B, G, C * 34, D)

        scale = jnp.float32(self.head_dim**-0.5)
        ev_len = k_ev.shape[2]
        ev_plus_1 = ev_len + 1
        k_sink_b = jnp.broadcast_to(
            self.k_sink.astype(k_ev.dtype)[None, :, None, :],
            (bsz, self.num_kv_heads, 1, self.head_dim),
        )
        v_sink_b = jnp.zeros((bsz, self.num_kv_heads, 1, self.head_dim), dtype=v_ev.dtype)
        k_all = jnp.concatenate([k_ev, k_sink_b], axis=2)
        v_all = jnp.concatenate([v_ev, v_sink_b], axis=2)
        mask_all = jnp.concatenate([q_to_ev_mask, jnp.ones((bsz, c_len, 1), dtype=jnp.bool_)], axis=-1)

        scores = (
            jnp.einsum("bgqd,bgkd->bgqk", q_hf, k_all, preferred_element_type=jnp.float32) * scale
        ).reshape(bsz, self.num_kv_heads, c_len, num_tiles, ev_plus_1)
        scores = jnp.where(mask_all[:, None, :, None, :], scores, jnp.float32(-1e9))
        weights = jax.nn.softmax(scores, axis=-1).astype(self.dtype).reshape(
            bsz, self.num_kv_heads, q_len, ev_plus_1
        )
        ctx_hf = jnp.einsum("bgqk,bgkd->bgqd", weights, v_all, preferred_element_type=jnp.float32).astype(
            self.dtype
        )
        ctx_tiles = jnp.swapaxes(ctx_hf, 1, 2).reshape(bsz, c_len, num_tiles, self.num_kv_heads * self.head_dim)
        out = self.out_proj(ctx_tiles).reshape(bsz, c_len, num_tiles * self.out_per_tile)
        return self.out_norm(out).astype(jnp.float32)


class GQAAttention2DRoPE(nn.Module):
    """Grouped-Query Attention with per-head QK-RMSNorm and 2D `(Time, Mod-4 Cyclic Wind)` RoPE."""

    d_model: int
    num_heads: int
    num_kv_heads: int
    dtype: DTypeLike = jnp.float32

    def setup(self) -> None:
        self.head_dim = self.d_model // self.num_heads
        self.num_groups = self.num_heads // self.num_kv_heads
        self.q_proj = LinearWeight(
            self.num_heads * self.head_dim, dtype=self.dtype, kernel_init=orthogonal(1.0)
        )
        self.k_proj = LinearWeight(
            self.num_kv_heads * self.head_dim, dtype=self.dtype, kernel_init=orthogonal(1.0)
        )
        self.v_proj = LinearWeight(
            self.num_kv_heads * self.head_dim, dtype=self.dtype, kernel_init=orthogonal(1.0)
        )
        self.o_proj = nn.Dense(self.d_model, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype)
        self.q_norm = RMSNorm(dtype=self.dtype)
        self.k_norm = RMSNorm(dtype=self.dtype)

    def _project_qkv(self, x: jax.Array, rope: RopeCache) -> tuple[jax.Array, jax.Array, jax.Array]:
        bsz, seq_len, in_dim = x.shape
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        w_qkv = jnp.concatenate([self.q_proj(in_dim), self.k_proj(in_dim), self.v_proj(in_dim)], axis=-1)
        qkv = jnp.matmul(x.astype(self.dtype), w_qkv)
        q = self.q_norm(qkv[..., :q_dim].reshape(bsz, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(qkv[..., q_dim : q_dim + kv_dim].reshape(bsz, seq_len, self.num_kv_heads, self.head_dim))
        v = qkv[..., q_dim + kv_dim :].reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
        q = apply_precomputed_2d_rope(q, rope)
        k = apply_precomputed_2d_rope(k, rope)
        return q, k, v

    def _attend(self, q: jax.Array, k: jax.Array, v: jax.Array, attn_mask: jax.Array) -> jax.Array:
        bsz, q_len, _, _ = q.shape
        q_grp = q.reshape(bsz, q_len, self.num_kv_heads, self.num_groups, self.head_dim)
        scale = jnp.float32(self.head_dim**-0.5)
        scores = jnp.einsum("bqgjd,bkgd->bgjqk", q_grp, k, preferred_element_type=jnp.float32) * scale
        scores = jnp.where(attn_mask[:, :, None, :, :], scores, jnp.float32(-1e9))
        weights = jax.nn.softmax(scores, axis=-1)
        ctx = jnp.einsum(
            "bgjqk,bkgd->bqgjd",
            weights.astype(self.dtype),
            v,
            preferred_element_type=jnp.float32,
        ).astype(self.dtype)
        return self.o_proj(ctx.reshape(bsz, q_len, self.d_model))

    def forward_masked(
        self,
        x: jax.Array,
        rope: RopeCache,
        attn_mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        q, k, v = self._project_qkv(x, rope)
        return self._attend(q, k, v, attn_mask), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2)

    def forward_masked_only(
        self,
        x: jax.Array,
        rope: RopeCache,
        attn_mask: jax.Array,
    ) -> jax.Array:
        q, k, v = self._project_qkv(x, rope)
        return self._attend(q, k, v, attn_mask)

    def fused_event_and_query_step(
        self,
        x_pair: jax.Array,
        rope_pair: RopeCache,
        k_cache: jax.Array,
        v_cache: jax.Array,
        cache_len: jax.Array,
        new_cache_len: jax.Array,
        has_new: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Single-pass fused `[public_event, private_query]` step on head-first `(B, G, S, D)` KV caches."""
        bsz = x_pair.shape[0]
        q_pair, k_pair, v_pair = self._project_qkv(x_pair, rope_pair)
        b_idx = jnp.arange(bsz, dtype=jnp.int32)
        write_idx = jnp.minimum(cache_len, MAX_CACHE_EVENTS - 1)

        cur_k = k_cache[b_idx, :, write_idx, :]
        cur_v = v_cache[b_idx, :, write_idx, :]
        write_k = jnp.where(has_new[:, None, None], k_pair[:, 0].astype(k_cache.dtype), cur_k)
        write_v = jnp.where(has_new[:, None, None], v_pair[:, 0].astype(v_cache.dtype), cur_v)
        new_k = k_cache.at[b_idx, :, write_idx, :].set(write_k)
        new_v = v_cache.at[b_idx, :, write_idx, :].set(write_v)

        q_grp = jnp.swapaxes(
            q_pair.reshape(bsz, 2, self.num_kv_heads, self.num_groups, self.head_dim), 1, 2
        )  # (B, G, 2, J, D)
        q_flat = q_grp.reshape(bsz, self.num_kv_heads, 2 * self.num_groups, self.head_dim)
        scale = jnp.float32(self.head_dim**-0.5)

        scores_cache = (
            jnp.einsum("bgqd,bgkd->bgqk", q_flat, new_k, preferred_element_type=jnp.float32) * scale
        ).reshape(bsz, self.num_kv_heads, 2, self.num_groups, MAX_CACHE_EVENTS)
        idx = jnp.arange(MAX_CACHE_EVENTS, dtype=jnp.int32)[None, :]
        mask_ev = idx <= write_idx[:, None]
        mask_q = idx < new_cache_len[:, None]
        mask_both = jnp.stack([mask_ev, mask_q], axis=1)[:, None, :, None, :]
        scores_cache = jnp.where(mask_both, scores_cache, jnp.float32(-1e9))

        k_q = k_pair[:, 1, :, :]
        v_q = v_pair[:, 1, :, :]
        score_q_self = (
            jnp.einsum("bgjd,bgd->bgj", q_grp[:, :, 1, :, :], k_q, preferred_element_type=jnp.float32) * scale
        )[..., None]
        col_self = jnp.stack([jnp.full_like(score_q_self, jnp.float32(-1e9)), score_q_self], axis=2)

        weights_all = jax.nn.softmax(jnp.concatenate([scores_cache, col_self], axis=-1), axis=-1)
        w_cache = weights_all[..., :MAX_CACHE_EVENTS].astype(self.dtype).reshape(
            bsz, self.num_kv_heads, 2 * self.num_groups, MAX_CACHE_EVENTS
        )
        w_self_q = weights_all[:, :, 1, :, MAX_CACHE_EVENTS:].astype(jnp.float32)

        ctx_both = jnp.einsum("bgqk,bgkd->bgqd", w_cache, new_v, preferred_element_type=jnp.float32).reshape(
            bsz, self.num_kv_heads, 2, self.num_groups, self.head_dim
        )
        ctx_q_self = w_self_q * v_q[:, :, None, :].astype(jnp.float32)
        ctx_both = ctx_both.at[:, :, 1, :, :].add(ctx_q_self).astype(self.dtype)
        return self.o_proj(jnp.swapaxes(ctx_both, 1, 2).reshape(bsz, 2, self.d_model)), new_k, new_v


class CausalTransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with GQA + 2D RoPE + SwiGLU FFN."""

    d_model: int
    num_heads: int
    num_kv_heads: int
    ffn_mult: float = 2.6667
    dtype: DTypeLike = jnp.float32

    def setup(self) -> None:
        self.attn_norm = RMSNorm(dtype=self.dtype)
        self.attn = GQAAttention2DRoPE(
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            dtype=self.dtype,
        )
        self.ffn_norm = RMSNorm(dtype=self.dtype)
        self.ffn = SwiGLUFFN(dim=self.d_model, mult=self.ffn_mult, dtype=self.dtype)

    def forward_masked(
        self,
        x: jax.Array,
        rope: RopeCache,
        attn_mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        attn_out, k, v = self.attn.forward_masked(self.attn_norm(x), rope, attn_mask)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, k, v

    def forward_masked_only(
        self,
        x: jax.Array,
        rope: RopeCache,
        attn_mask: jax.Array,
    ) -> jax.Array:
        x = x + self.attn.forward_masked_only(self.attn_norm(x), rope, attn_mask)
        return x + self.ffn(self.ffn_norm(x))

    def fused_event_and_query_step(
        self,
        x_pair: jax.Array,
        rope_pair: RopeCache,
        k_cache: jax.Array,
        v_cache: jax.Array,
        cache_len: jax.Array,
        new_cache_len: jax.Array,
        has_new: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        attn_out, new_k, new_v = self.attn.fused_event_and_query_step(
            self.attn_norm(x_pair), rope_pair, k_cache, v_cache, cache_len, new_cache_len, has_new
        )
        x_pair = x_pair + attn_out
        x_pair = x_pair + self.ffn(self.ffn_norm(x_pair))
        return x_pair, new_k, new_v


class SeqTransformerTrunk(nn.Module):
    """Shared public Causal Transformer trunk with KV-cache, packed-chunk, and single-obs paths."""

    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 2
    ffn_mult: float = 2.6667
    stem_channels: int = 128
    stem_blocks: int = 3
    remat: bool = False
    tile_skip: bool = False
    tile_cross_attn: bool = False
    dtype: DTypeLike = jnp.bfloat16

    def setup(self) -> None:
        self.event_embedder = PublicEventEmbedder(d_model=self.d_model, dtype=self.dtype)
        self.tile_stem = CompactTileStem(
            stem_channels=self.stem_channels,
            stem_blocks=self.stem_blocks,
            d_model=self.d_model,
            dtype=self.dtype,
        )
        self.blocks = [
            CausalTransformerBlock(
                d_model=self.d_model,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                ffn_mult=self.ffn_mult,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]
        self.final_norm = RMSNorm(dtype=self.dtype)
        if self.tile_skip:
            self.tile_skip_norm = nn.LayerNorm(dtype=self.dtype)
        if self.tile_cross_attn:
            self.tile_cross_readout = TileHistoryCrossReadout(
                num_kv_heads=self.num_kv_heads,
                head_dim=self.d_model // self.num_heads,
                dtype=self.dtype,
            )

    def forward_sequence(
        self,
        tokens: jax.Array,
        tau: jax.Array,
        wind: jax.Array,
        attn_mask: jax.Array,
    ) -> tuple[jax.Array, KVCache]:
        """Run all layers on `(B, S, d_model)` and return `(h_out, kv_cache)`.

        `kv_cache` is a layer-first tuple of head-first `(k_l, v_l)` pairs, each `(B, num_kv_heads, S, head_dim)`.
        """
        x = tokens.astype(self.dtype)
        rope = precompute_2d_rope(tau, wind, self.d_model // self.num_heads)
        layer_kvs: list[LayerKV] = []
        for blk in self.blocks:
            x, k, v = blk.forward_masked(x, rope, attn_mask)
            layer_kvs.append((k, v))
        return x, tuple(layer_kvs)

    def forward_sequence_only(
        self,
        tokens: jax.Array,
        tau: jax.Array,
        wind: jax.Array,
        attn_mask: jax.Array,
        remat: bool = True,
    ) -> jax.Array:
        """Run all layers without materializing a KV cache stack (optionally rematerializing per block)."""
        x = tokens.astype(self.dtype)
        rope = precompute_2d_rope(tau, wind, self.d_model // self.num_heads)
        for blk in self.blocks:
            if remat:
                x = nn.remat(lambda m, xi, ri, mi: m.forward_masked_only(xi, ri, mi))(
                    blk, x, rope, attn_mask
                )
            else:
                x = blk.forward_masked_only(x, rope, attn_mask)
        return x

    def forward_sequence_with_top_kv(
        self,
        tokens: jax.Array,
        tau: jax.Array,
        wind: jax.Array,
        attn_mask: jax.Array,
        remat: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run all layers and return `(h_out, k_top, v_top)` from the final Transformer block."""
        x = tokens.astype(self.dtype)
        rope = precompute_2d_rope(tau, wind, self.d_model // self.num_heads)
        for blk in self.blocks[:-1]:
            if remat:
                x = nn.remat(lambda m, xi, ri, mi: m.forward_masked_only(xi, ri, mi))(
                    blk, x, rope, attn_mask
                )
            else:
                x = blk.forward_masked_only(x, rope, attn_mask)
        x, k_top, v_top = self.blocks[-1].forward_masked(x, rope, attn_mask)
        return x, k_top, v_top

    def encode_query_token(self, tiles: jax.Array) -> Any:
        """Run `CompactTileStem` to produce `q_tok` (v1) or `(q_tok, skip_feat, q_tiles)` (v2)."""
        if not self.tile_skip and not self.tile_cross_attn:
            return self.tile_stem(tiles)
        q_tok, tile_flat, h_stem = self.tile_stem(tiles, return_tile_feats=True)
        skip_feat = (
            self.tile_skip_norm(tile_flat).astype(jnp.float32)
            if self.tile_skip
            else jnp.zeros((tiles.shape[0], 0), dtype=jnp.float32)
        )
        q_tiles = (
            self.tile_cross_readout.project_tile_queries(h_stem)
            if self.tile_cross_attn
            else jnp.zeros((tiles.shape[0], 0), dtype=self.dtype)
        )
        return (q_tok, skip_feat, q_tiles)

    def prefill_public_cache(
        self,
        action_history: jax.Array,
        round_hdr: jax.Array,
        seat_wind: jax.Array,
    ) -> tuple[KVCache, jax.Array]:
        """Prefill layer-tuple `MAX_CACHE_EVENTS` public KV cache from `obs`."""
        bsz = action_history.shape[0]
        seat_wind_i32 = seat_wind.astype(jnp.int32)
        ah = action_history[:, :, :MAX_CACHE_EVENTS]
        ev_act = ah[:, 1, :].astype(jnp.int32)
        ev_tsumo = ah[:, 2, :].astype(jnp.int32)
        ev_wind = jnp.mod(ah[:, 0, :].astype(jnp.int32) + seat_wind_i32[:, None], 4)
        round_step = jnp.minimum((action_history[:, 1, :] >= 0).sum(axis=-1).astype(jnp.int32), MAX_CACHE_EVENTS)

        hdr_b = jnp.broadcast_to(round_hdr[:, None, :], (bsz, MAX_CACHE_EVENTS, 6))
        ev_toks = self.event_embedder(ev_act, ev_wind, ev_tsumo, hdr_b)
        idx = jnp.arange(MAX_CACHE_EVENTS, dtype=jnp.int32)
        ev_tau = jnp.broadcast_to(idx[None, :], (bsz, MAX_CACHE_EVENTS))

        valid = idx[None, :] < round_step[:, None]  # (B, MAX_CACHE_EVENTS)
        causal = idx[None, :, None] >= idx[None, None, :]  # (1, MAX_CACHE_EVENTS, MAX_CACHE_EVENTS)
        diag = jnp.eye(MAX_CACHE_EVENTS, dtype=jnp.bool_)[None, :, :]
        attn_mask = ((valid[:, :, None] & valid[:, None, :] & causal) | diag)[:, None, :, :]

        _, kv_cache = self.forward_sequence(ev_toks, ev_tau, ev_wind, attn_mask)
        return kv_cache, round_step

    def step_cache_with_query_token(
        self,
        kv_cache: KVCache,
        cache_len: jax.Array,
        has_new_ev: jax.Array,
        new_ev_act: jax.Array,
        new_ev_wind: jax.Array,
        new_ev_tsumo: jax.Array,
        round_hdr: jax.Array,
        q_encoded: Any,
        seat_wind: jax.Array,
    ) -> tuple[jax.Array, KVCache, jax.Array]:
        """Single-pass fused O(1) public event append + O(1) private query using pre-encoded `q_encoded`."""
        if isinstance(q_encoded, tuple):
            q_tok, skip_feat, q_tiles = q_encoded
        else:
            q_tok = q_encoded
            skip_feat = None
            q_tiles = None

        has_new_b = has_new_ev.astype(jnp.bool_)
        ev_tok = self.event_embedder(
            new_ev_act[:, None],
            new_ev_wind[:, None],
            new_ev_tsumo[:, None],
            round_hdr[:, None, :],
        )  # (B, 1, d_model)
        tau_ev = jnp.minimum(cache_len, MAX_CACHE_EVENTS - 1)[:, None]
        wind_ev = new_ev_wind[:, None].astype(jnp.int32)
        new_cache_len = jnp.minimum(cache_len + has_new_b.astype(jnp.int32), MAX_CACHE_EVENTS)

        x_q = q_tok[:, None, :].astype(self.dtype)
        tau_q = new_cache_len[:, None]
        wind_q = seat_wind[:, None].astype(jnp.int32)

        x_pair = jnp.concatenate([ev_tok.astype(self.dtype), x_q], axis=1)  # (B, 2, d_model)
        tau_pair = jnp.concatenate([tau_ev, tau_q], axis=1)
        wind_pair = jnp.concatenate([wind_ev, wind_q], axis=1)
        rope_pair = precompute_2d_rope(tau_pair, wind_pair, self.d_model // self.num_heads)

        new_layer_kvs: list[LayerKV] = []
        for l_idx, blk in enumerate(self.blocks):
            k_c, v_c = kv_cache[l_idx]
            x_pair, new_k, new_v = blk.fused_event_and_query_step(
                x_pair, rope_pair, k_c, v_c, cache_len, new_cache_len, has_new_b
            )
            new_layer_kvs.append((new_k, new_v))

        h_seq = self.final_norm(x_pair[:, 1, :]).astype(jnp.float32)
        parts = [h_seq]
        if self.tile_skip:
            assert skip_feat is not None
            parts.append(skip_feat)
        if self.tile_cross_attn:
            assert q_tiles is not None
            k_top, v_top = new_layer_kvs[-1]
            valid_ev = (jnp.arange(MAX_CACHE_EVENTS, dtype=jnp.int32)[None, :] < new_cache_len[:, None])[:, None, :]
            cross_feat = self.tile_cross_readout.attend_projected(
                q_tiles[:, None],
                new_cache_len[:, None],
                seat_wind[:, None].astype(jnp.int32),
                k_top,
                v_top,
                valid_ev,
            )[:, 0, :]
            parts.append(cross_feat)
        h_pub = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)
        return h_pub, tuple(new_layer_kvs), new_cache_len

    def step_cache_and_query(
        self,
        kv_cache: KVCache,
        cache_len: jax.Array,
        has_new_ev: jax.Array,
        new_ev_act: jax.Array,
        new_ev_wind: jax.Array,
        new_ev_tsumo: jax.Array,
        round_hdr: jax.Array,
        tiles: jax.Array,
        seat_wind: jax.Array,
    ) -> tuple[jax.Array, KVCache, jax.Array]:
        """O(1) append 0/1 public event into `kv_cache`, then O(1) query 1 private decision token."""
        q_encoded = self.encode_query_token(tiles)
        return self.step_cache_with_query_token(
            kv_cache, cache_len, has_new_ev, new_ev_act, new_ev_wind, new_ev_tsumo, round_hdr, q_encoded, seat_wind
        )

    def forward_packed_chunk(
        self,
        tiles_chunk: jax.Array,
        packed: PackedRoundSequence,
    ) -> jax.Array:
        """Run 2D-masked causal prefill on `(B_chunks, C, 34, 313)` + batched `PackedRoundSequence`."""
        bsz, chunk_len = tiles_chunk.shape[:2]
        num_events, padded_s = packed_seq_lengths(chunk_len)
        pad_tail = padded_s - (num_events + chunk_len)

        ev_toks = self.event_embedder(packed.ev_act, packed.ev_wind, packed.ev_tsumo, packed.ev_hdr)
        tiles_flat = tiles_chunk.reshape(bsz * chunk_len, 34, tiles_chunk.shape[-1])
        if not self.tile_skip and not self.tile_cross_attn:
            q_toks = self.tile_stem(tiles_flat).reshape(bsz, chunk_len, self.d_model)
            tile_flat = None
            h_stem_flat = None
        else:
            q_flat, tile_flat, h_stem_flat = self.tile_stem(tiles_flat, return_tile_feats=True)
            q_toks = q_flat.reshape(bsz, chunk_len, self.d_model)

        if pad_tail > 0:
            pad_toks = jnp.zeros((bsz, pad_tail, self.d_model), dtype=self.dtype)
            tokens = jnp.concatenate([ev_toks, q_toks, pad_toks], axis=1)
        else:
            tokens = jnp.concatenate([ev_toks, q_toks], axis=1)

        if self.tile_cross_attn:
            h_all, k_top, v_top = self.forward_sequence_with_top_kv(
                tokens, packed.all_tau, packed.all_wind, packed.attn_mask, remat=self.remat
            )
        else:
            h_all = self.forward_sequence_only(
                tokens, packed.all_tau, packed.all_wind, packed.attn_mask, remat=self.remat
            )
            k_top = None
            v_top = None

        h_seq = self.final_norm(h_all[:, num_events : num_events + chunk_len, :]).astype(jnp.float32)
        parts = [h_seq]
        if self.tile_skip:
            assert tile_flat is not None
            skip_c = self.tile_skip_norm(tile_flat.reshape(bsz, chunk_len, -1)).astype(jnp.float32)
            parts.append(skip_c)
        if self.tile_cross_attn:
            assert h_stem_flat is not None and k_top is not None and v_top is not None
            q_tiles_c = self.tile_cross_readout.project_tile_queries(h_stem_flat).reshape(
                bsz, chunk_len, 34, self.num_kv_heads, self.d_model // self.num_heads
            )
            q_tau = packed.all_tau[:, num_events : num_events + chunk_len]
            q_wind = packed.all_wind[:, num_events : num_events + chunk_len]
            q_to_ev = packed.attn_mask[:, 0, num_events : num_events + chunk_len, :num_events]
            cross_c = self.tile_cross_readout.attend_projected(
                q_tiles_c,
                q_tau,
                q_wind,
                k_top[:, :, :num_events, :],
                v_top[:, :, :num_events, :],
                q_to_ev,
            )
            parts.append(cross_c)
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)

    def __call__(self, actor_in: Mapping[str, jax.Array]) -> jax.Array:
        """Stateless single-observation forward (`[128 public events, 1 query]`, S=129)."""
        tiles = actor_in["tiles"]  # (B, 34, 313)
        action_history = actor_in["action_history"]  # (B, 3, 200)
        round_hdr = actor_in["round_header"]  # (B, 6)
        seat_wind = actor_in["seat_wind"].astype(jnp.int32)  # (B,)
        bsz = tiles.shape[0]

        ah = action_history[:, :, :MAX_CACHE_EVENTS]
        ev_act = ah[:, 1, :].astype(jnp.int32)
        ev_tsumo = ah[:, 2, :].astype(jnp.int32)
        ev_wind = jnp.mod(ah[:, 0, :].astype(jnp.int32) + seat_wind[:, None], 4)
        round_step = jnp.minimum((action_history[:, 1, :] >= 0).sum(axis=-1).astype(jnp.int32), MAX_CACHE_EVENTS)

        hdr_b = jnp.broadcast_to(round_hdr[:, None, :], (bsz, MAX_CACHE_EVENTS, 6))
        ev_toks = self.event_embedder(ev_act, ev_wind, ev_tsumo, hdr_b)
        if not self.tile_skip and not self.tile_cross_attn:
            q_tok = self.tile_stem(tiles)[:, None, :]
            tile_flat = None
            h_stem = None
        else:
            q_tok_1d, tile_flat, h_stem = self.tile_stem(tiles, return_tile_feats=True)
            q_tok = q_tok_1d[:, None, :]
        tokens = jnp.concatenate([ev_toks, q_tok], axis=1)  # (B, 129, d_model)

        idx = jnp.arange(MAX_CACHE_EVENTS, dtype=jnp.int32)
        ev_tau = jnp.broadcast_to(idx[None, :], (bsz, MAX_CACHE_EVENTS))
        all_tau = jnp.concatenate([ev_tau, round_step[:, None]], axis=1)
        all_wind = jnp.concatenate([ev_wind, seat_wind[:, None]], axis=1)

        valid = idx[None, :] < round_step[:, None]  # (B, 128)
        causal = idx[None, :, None] >= idx[None, None, :]  # (1, 128, 128)
        diag_ev = jnp.eye(MAX_CACHE_EVENTS, dtype=jnp.bool_)[None, :, :]
        ev_to_ev = (valid[:, :, None] & valid[:, None, :] & causal) | diag_ev  # (B, 128, 128)

        seq_len = MAX_CACHE_EVENTS + 1
        mask = jnp.broadcast_to(jnp.eye(seq_len, dtype=jnp.bool_)[None, :, :], (bsz, seq_len, seq_len))
        mask = mask.at[:, :MAX_CACHE_EVENTS, :MAX_CACHE_EVENTS].set(ev_to_ev)
        mask = mask.at[:, MAX_CACHE_EVENTS, :MAX_CACHE_EVENTS].set(valid)

        if self.tile_cross_attn:
            h_all, k_top, v_top = self.forward_sequence_with_top_kv(
                tokens, all_tau, all_wind, mask[:, None, :, :], remat=False
            )
        else:
            h_all = self.forward_sequence_only(tokens, all_tau, all_wind, mask[:, None, :, :], remat=False)
            k_top = None
            v_top = None

        h_seq = self.final_norm(h_all[:, MAX_CACHE_EVENTS, :]).astype(jnp.float32)
        parts = [h_seq]
        if self.tile_skip:
            assert tile_flat is not None
            parts.append(self.tile_skip_norm(tile_flat).astype(jnp.float32))
        if self.tile_cross_attn:
            assert h_stem is not None and k_top is not None and v_top is not None
            q_tiles = self.tile_cross_readout.project_tile_queries(h_stem)[:, None]
            cross_1 = self.tile_cross_readout.attend_projected(
                q_tiles,
                round_step[:, None],
                seat_wind[:, None],
                k_top[:, :, :MAX_CACHE_EVENTS, :],
                v_top[:, :, :MAX_CACHE_EVENTS, :],
                valid[:, None, :],
            )[:, 0, :]
            parts.append(cross_1)
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


class SeqTransformerPolicyNet(nn.Module):
    """Actor-only view matching `PublicTrunk`, `PolicyDense_0`, `PolicyDense_1` of SeqTransformerActorCritic."""

    num_actions: int
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 2
    ffn_mult: float = 2.6667
    stem_channels: int = 128
    stem_blocks: int = 3
    tile_skip: bool = False
    tile_cross_attn: bool = False
    dtype: DTypeLike = jnp.float32
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    def setup(self) -> None:
        self.PublicTrunk = SeqTransformerTrunk(
            d_model=self.d_model,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            ffn_mult=self.ffn_mult,
            stem_channels=self.stem_channels,
            stem_blocks=self.stem_blocks,
            tile_skip=self.tile_skip,
            tile_cross_attn=self.tile_cross_attn,
            dtype=self.dtype,
        )
        self.PolicyDense_0 = nn.Dense(512, kernel_init=orthogonal(2**0.5))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        self.PolicyDense_1 = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init)

    def _policy_head(self, h_pub: jax.Array) -> jax.Array:
        return self.PolicyDense_1(nn.relu(self.PolicyDense_0(h_pub)))

    def encode_query_token(self, tiles: jax.Array) -> jax.Array:
        return self.PublicTrunk.encode_query_token(tiles)

    def prefill_public_cache(
        self,
        action_history: jax.Array,
        round_hdr: jax.Array,
        seat_wind: jax.Array,
    ) -> tuple[KVCache, jax.Array]:
        return self.PublicTrunk.prefill_public_cache(action_history, round_hdr, seat_wind)

    def step_cache_with_encoded(
        self,
        kv_cache: KVCache,
        cache_len: jax.Array,
        has_new_ev: jax.Array,
        new_ev_act: jax.Array,
        new_ev_wind: jax.Array,
        new_ev_tsumo: jax.Array,
        round_hdr: jax.Array,
        q_tok: jax.Array,
        seat_wind: jax.Array,
    ) -> tuple[jax.Array, KVCache, jax.Array]:
        h_pub, new_kv_cache, new_cache_len = self.PublicTrunk.step_cache_with_query_token(
            kv_cache, cache_len, has_new_ev, new_ev_act, new_ev_wind, new_ev_tsumo, round_hdr, q_tok, seat_wind
        )
        return self._policy_head(h_pub), new_kv_cache, new_cache_len

    def step_cache_and_query(
        self,
        kv_cache: KVCache,
        cache_len: jax.Array,
        has_new_ev: jax.Array,
        new_ev_act: jax.Array,
        new_ev_wind: jax.Array,
        new_ev_tsumo: jax.Array,
        round_hdr: jax.Array,
        tiles: jax.Array,
        seat_wind: jax.Array,
    ) -> tuple[jax.Array, KVCache, jax.Array]:
        h_pub, new_kv_cache, new_cache_len = self.PublicTrunk.step_cache_and_query(
            kv_cache, cache_len, has_new_ev, new_ev_act, new_ev_wind, new_ev_tsumo, round_hdr, tiles, seat_wind
        )
        return self._policy_head(h_pub), new_kv_cache, new_cache_len

    def __call__(self, actor_in: Mapping[str, jax.Array]) -> jax.Array:
        return self._policy_head(self.PublicTrunk(actor_in))


class SeqTransformerActorCritic(nn.Module):
    """Route 1 Actor-Critic supporting `fused_oracle` (with oracle_dropout) and `shared`."""

    num_actions: int
    num_bins: int = 193
    critic_mode: str = "fused_oracle"
    d_model: int = 256
    num_layers: int = 6
    num_heads: int = 8
    num_kv_heads: int = 2
    ffn_mult: float = 2.6667
    stem_channels: int = 128
    stem_blocks: int = 3
    oracle_channels: int = 128
    oracle_blocks: int = 2
    oracle_dropout: float = 0.25
    remat: bool = False
    tile_skip: bool = False
    tile_cross_attn: bool = False
    dtype: DTypeLike = jnp.bfloat16
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    def setup(self) -> None:
        self.PublicTrunk = SeqTransformerTrunk(
            d_model=self.d_model,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            ffn_mult=self.ffn_mult,
            stem_channels=self.stem_channels,
            stem_blocks=self.stem_blocks,
            remat=self.remat,
            tile_skip=self.tile_skip,
            tile_cross_attn=self.tile_cross_attn,
            dtype=self.dtype,
        )
        self.PolicyDense_0 = nn.Dense(512, kernel_init=orthogonal(2**0.5))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        self.PolicyDense_1 = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init)
        if self.critic_mode == "fused_oracle":
            self.OracleEncoder_0 = OracleEncoder(
                channels=self.oracle_channels,
                blocks=self.oracle_blocks,
                dtype=self.dtype,
            )
        self.ValueDense_0 = nn.Dense(512, kernel_init=orthogonal(2**0.5))
        self.ValueDense_1 = nn.Dense(self.num_bins, kernel_init=orthogonal(0.01))

    def _heads(
        self,
        h_pub: jax.Array,
        oracle_extra: jax.Array,
        deterministic: bool,
    ) -> tuple[jax.Array, jax.Array]:
        logits = self.PolicyDense_1(nn.relu(self.PolicyDense_0(h_pub)))
        if self.critic_mode == "fused_oracle":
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
            h_oracle = self.OracleEncoder_0(oracle_in)
            v_in = jnp.concatenate([h_pub, h_oracle], axis=-1)
        else:
            v_in = h_pub
        value_logits = self.ValueDense_1(nn.relu(self.ValueDense_0(v_in)))
        return logits, value_logits

    def encode_decision_inputs(
        self,
        tiles: jax.Array,
        oracle_extra: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Encode 34-tile public stem and optional Oracle encoder in L2-resident rollout chunks."""
        q_tok = self.PublicTrunk.encode_query_token(tiles)
        if self.critic_mode == "fused_oracle":
            h_oracle = self.OracleEncoder_0(oracle_extra)
        else:
            h_oracle = jnp.zeros((tiles.shape[0], 0), dtype=jnp.float32)
        return q_tok, h_oracle

    def _heads_from_encoded(
        self,
        h_pub: jax.Array,
        h_oracle: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        logits = self.PolicyDense_1(nn.relu(self.PolicyDense_0(h_pub)))
        v_in = jnp.concatenate([h_pub, h_oracle], axis=-1) if self.critic_mode == "fused_oracle" else h_pub
        value_logits = self.ValueDense_1(nn.relu(self.ValueDense_0(v_in)))
        return logits, value_logits

    def prefill_public_cache(
        self,
        action_history: jax.Array,
        round_hdr: jax.Array,
        seat_wind: jax.Array,
    ) -> tuple[KVCache, jax.Array]:
        return self.PublicTrunk.prefill_public_cache(action_history, round_hdr, seat_wind)

    def step_cache_with_encoded(
        self,
        kv_cache: KVCache,
        cache_len: jax.Array,
        has_new_ev: jax.Array,
        new_ev_act: jax.Array,
        new_ev_wind: jax.Array,
        new_ev_tsumo: jax.Array,
        round_hdr: jax.Array,
        q_tok: jax.Array,
        seat_wind: jax.Array,
        h_oracle: jax.Array,
    ) -> tuple[jax.Array, jax.Array, KVCache, jax.Array]:
        h_pub, new_kv_cache, new_cache_len = self.PublicTrunk.step_cache_with_query_token(
            kv_cache, cache_len, has_new_ev, new_ev_act, new_ev_wind, new_ev_tsumo, round_hdr, q_tok, seat_wind
        )
        logits, value_logits = self._heads_from_encoded(h_pub, h_oracle)
        return logits, value_logits, new_kv_cache, new_cache_len

    def step_cache_and_query(
        self,
        kv_cache: KVCache,
        cache_len: jax.Array,
        has_new_ev: jax.Array,
        new_ev_act: jax.Array,
        new_ev_wind: jax.Array,
        new_ev_tsumo: jax.Array,
        round_hdr: jax.Array,
        tiles: jax.Array,
        seat_wind: jax.Array,
        oracle_extra: jax.Array,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array, KVCache, jax.Array]:
        h_pub, new_kv_cache, new_cache_len = self.PublicTrunk.step_cache_and_query(
            kv_cache, cache_len, has_new_ev, new_ev_act, new_ev_wind, new_ev_tsumo, round_hdr, tiles, seat_wind
        )
        logits, value_logits = self._heads(h_pub, oracle_extra, deterministic=deterministic)
        return logits, value_logits, new_kv_cache, new_cache_len

    def forward_packed_chunk(
        self,
        tiles_chunk: jax.Array,
        packed: PackedRoundSequence,
        oracle_extra_chunk: jax.Array,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        bsz, chunk_len = tiles_chunk.shape[:2]
        h_pub = self.PublicTrunk.forward_packed_chunk(tiles_chunk, packed).reshape(bsz * chunk_len, -1)
        oracle_flat = oracle_extra_chunk.reshape(bsz * chunk_len, *oracle_extra_chunk.shape[2:])
        logits, value_logits = self._heads(h_pub, oracle_flat, deterministic=deterministic)
        return logits.reshape(bsz, chunk_len, self.num_actions), value_logits.reshape(bsz, chunk_len, self.num_bins)

    def __call__(
        self,
        actor_in: Mapping[str, jax.Array],
        oracle_extra: jax.Array,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        h_pub = self.PublicTrunk(actor_in)
        return self._heads(h_pub, oracle_extra, deterministic=deterministic)


class SeqTransformerHandles(NamedTuple):
    """Bound callables used by `seq_ppo.py` for KV-cached rollout and 2D-masked chunk prefill."""

    prefill_cache: Any
    encode_decision_inputs: Any
    step_cache_with_encoded: Any
    step_cache_and_query: Any
    prefill_actor_cache: Any
    encode_actor_query: Any
    step_actor_cache_with_encoded: Any
    step_actor_cache_and_query: Any
    forward_packed_chunk: Any
