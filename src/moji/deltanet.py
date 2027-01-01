"""Route 2: Chunkwise Parallel Gated DeltaNet Recurrent KV + 34-Tile TileConv Hybrid."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp

# Import Mahjax at module level so its caches never capture JAX tracers.
import mahjax  # noqa: F401
from jax.typing import DTypeLike

from moji.network import (
    OracleEncoder,
    ResNetBackbone,
    make_policy_bias_init,
    orthogonal,
)

CHUNK_SIZE = 16
MAX_ROUND_EVENTS = 200
DELTANET_WINDOW = 128  # 8 * CHUNK_SIZE; legal 4p Riichi rounds have < 100 recorded events.
PADDED_EVENTS = ((MAX_ROUND_EVENTS + CHUNK_SIZE - 1) // CHUNK_SIZE) * CHUNK_SIZE  # 208


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32."""

    eps: float = 1e-6
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        scale = self.param("scale", nn.initializers.ones, (x.shape[-1],))
        x_f32 = x.astype(jnp.float32)
        inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + self.eps)
        return (x_f32 * inv_rms * scale.astype(jnp.float32)).astype(self.dtype)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block with fused gate+up projection and 16-aligned hidden dimension."""

    dim: int
    mult: float = 2.6667
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        hidden = max(16, ((int(round(self.dim * self.mult)) + 15) // 16) * 16)
        in_dim = x.shape[-1]
        w_gate = LinearWeight(hidden, dtype=self.dtype, kernel_init=orthogonal(2**0.5), name="Dense_0")(in_dim)
        w_up = LinearWeight(hidden, dtype=self.dtype, kernel_init=orthogonal(1.0), name="Dense_1")(in_dim)
        gate_up = jnp.matmul(x.astype(self.dtype), jnp.concatenate([w_gate, w_up], axis=-1))
        gated = jax.nn.silu(gate_up[..., :hidden]) * gate_up[..., hidden:]
        return nn.Dense(self.dim, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="Dense_2")(gated)


class OneHotEmbed(nn.Module):
    """Checkpoint-compatible `nn.Embed` drop-in returning `(one_hot, weight)` for fused Tensor Core GEMM.

    Preserves the exact Flax parameter path (`<name>/embedding`), shape `(num_embeddings, features)`,
    `param_dtype` (`float32`), and default initializer (`nn.linear.default_embed_init`) of `nn.Embed`,
    while avoiding backward `scatter-add` (`atomicAdd`) contention on small embedding tables.
    """

    num_embeddings: int
    features: int
    dtype: DTypeLike = jnp.float32
    param_dtype: DTypeLike = jnp.float32
    embedding_init: Any = nn.linear.default_embed_init

    @nn.compact
    def __call__(self, inputs: jax.Array) -> tuple[jax.Array, jax.Array]:
        embedding = self.param(
            "embedding",
            self.embedding_init,
            (self.num_embeddings, self.features),
            self.param_dtype,
        )
        oh = jax.nn.one_hot(inputs, self.num_embeddings, dtype=self.dtype)
        return oh, jnp.asarray(embedding, self.dtype)


class LinearWeight(nn.Module):
    """Checkpoint-compatible `nn.Dense(use_bias=False)` weight holder for fused horizontal GEMMs."""

    features: int
    dtype: DTypeLike = jnp.float32
    param_dtype: DTypeLike = jnp.float32
    kernel_init: Any = orthogonal(1.0)

    @nn.compact
    def __call__(self, in_features: int) -> jax.Array:
        kernel = self.param(
            "kernel",
            self.kernel_init,
            (in_features, self.features),
            self.param_dtype,
        )
        return jnp.asarray(kernel, self.dtype)


def fused_one_hot_embed(pairs: Sequence[tuple[jax.Array, jax.Array]]) -> jax.Array:
    """Compute `sum_i (oh_i @ w_i)` as one concatenated Tensor Core GEMM (zero scatter-add atomics)."""
    x_cat = jnp.concatenate([oh for oh, _ in pairs], axis=-1)
    w_cat = jnp.concatenate([w for _, w in pairs], axis=0)
    return jnp.matmul(x_cat, w_cat)


def gated_deltanet_recurrent_step(
    s_prev: jax.Array,
    q_hat: jax.Array,
    k_hat: jax.Array,
    v: jax.Array,
    log_alpha: jax.Array,
    beta: jax.Array,
    valid: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact O(1) single-step Gated DeltaNet fast-weight associative KV update in float32.

    Args:
      s_prev: `(B, H, D, D)` previous fast-weight KV matrix `[B, H, Dv, Dk]`.
      q_hat, k_hat, v: `(B, H, D)` query, L2-normalized key, and value vectors.
      log_alpha: `(B, H)` non-positive log-decay (`<= 0`).
      beta: `(B, H)` delta-rule write strength in `(0, 1)`.
      valid: `(B,)` boolean mask; invalid slots perform an exact identity transition.

    Returns:
      `(s_next, o_step)` with shapes `(B, H, D, D)` and `(B, H, D)` in float32.
    """
    s_prev_f = s_prev.astype(jnp.float32)
    q_f = q_hat.astype(jnp.float32)
    k_f = k_hat.astype(jnp.float32)
    v_f = v.astype(jnp.float32)
    log_a_f = log_alpha.astype(jnp.float32)
    beta_f = beta.astype(jnp.float32)
    valid_b = valid.astype(jnp.bool_)

    alpha = jnp.where(valid_b[:, None], jnp.exp(log_a_f), jnp.float32(1.0))
    beta_eff = jnp.where(valid_b[:, None], beta_f, jnp.float32(0.0))

    s_dec = alpha[:, :, None, None] * s_prev_f
    v_pred = jnp.einsum("bhvk,bhk->bhv", s_dec, k_f)
    delta = beta_eff[:, :, None] * (v_f - v_pred)
    s_next = s_dec + jnp.einsum("bhv,bhk->bhvk", delta, k_f)
    o_step = jnp.where(
        valid_b[:, None, None],
        jnp.einsum("bhvk,bhk->bhv", s_next, q_f),
        jnp.float32(0.0),
    )
    return s_next, o_step


def gated_deltanet_chunked(
    q_hat: jax.Array,
    k_hat: jax.Array,
    v: jax.Array,
    log_alpha: jax.Array,
    beta: jax.Array,
    valid: jax.Array,
    s_init: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact chunkwise parallel WY-representation Gated DeltaNet scan (`CHUNK_SIZE = 16`).

    Keeps decay (`g`, `gamma`), nilpotent inverse `M = (I + T)^{-1}`, and recurrent state `s_in`
    in float32 for numerical stability while streaming sequence tensors and TensorCore contractions
    in `v.dtype` (bfloat16 on G4 GPU, float32 on CPU) with FP32 accumulation.

    Args:
      q_hat, k_hat, v: `(B, L, H, D)`.
      log_alpha, beta: `(B, L, H)` with `log_alpha <= 0`, `beta in (0, 1)`.
      valid: `(B, L)` boolean mask.
      s_init: optional `(B, H, D, D)` initial fast-weight state (zeros if None).

    Returns:
      `(outputs, s_final)` with shapes `(B, L, H, D)` (in `v.dtype`) and `(B, H, D, D)` (float32).
    """
    bsz, seq_len, num_heads, head_dim = q_hat.shape
    pad_len = (-seq_len) % CHUNK_SIZE
    valid_b = valid.astype(jnp.bool_)
    compute_dtype = v.dtype

    # Mask out invalid positions cleanly before chunking.
    zero_c = jnp.zeros((), dtype=compute_dtype)
    q_c_all = jnp.where(valid_b[:, :, None, None], q_hat.astype(compute_dtype), zero_c)
    k_c_all = jnp.where(valid_b[:, :, None, None], k_hat.astype(compute_dtype), zero_c)
    v_c_all = jnp.where(valid_b[:, :, None, None], v.astype(compute_dtype), zero_c)
    log_a_f = jnp.where(valid_b[:, :, None], log_alpha.astype(jnp.float32), jnp.float32(0.0))
    beta_f = jnp.where(valid_b[:, :, None], beta.astype(jnp.float32), jnp.float32(0.0))

    if pad_len > 0:
        q_c_all = jnp.pad(q_c_all, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        k_c_all = jnp.pad(k_c_all, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        v_c_all = jnp.pad(v_c_all, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        log_a_f = jnp.pad(log_a_f, ((0, 0), (0, pad_len), (0, 0)))
        beta_f = jnp.pad(beta_f, ((0, 0), (0, pad_len), (0, 0)))

    num_chunks = (seq_len + pad_len) // CHUNK_SIZE
    q_chunks = q_c_all.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads, head_dim).transpose(1, 0, 3, 2, 4)
    k_chunks = k_c_all.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads, head_dim).transpose(1, 0, 3, 2, 4)
    v_chunks = v_c_all.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads, head_dim).transpose(1, 0, 3, 2, 4)
    la_chunks = log_a_f.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads).transpose(1, 0, 3, 2)
    b_chunks = beta_f.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads).transpose(1, 0, 3, 2)

    strict_lower = jnp.tril(jnp.ones((CHUNK_SIZE, CHUNK_SIZE), dtype=jnp.bool_), k=-1)
    causal_lower = jnp.tril(jnp.ones((CHUNK_SIZE, CHUNK_SIZE), dtype=jnp.bool_), k=0)
    eye = jnp.eye(CHUNK_SIZE, dtype=jnp.float32)

    @jax.checkpoint
    def chunk_step(
        s_in: jax.Array,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        q_c, k_c, v_c, log_alpha_c, beta_c = inputs
        g = jnp.cumsum(log_alpha_c, axis=-1)  # (B, H, C) float32 <= 0
        gamma = jnp.exp(g)

        g_diff = g[..., :, None] - g[..., None, :]
        rel_strict = jnp.where(
            strict_lower, jnp.exp(jnp.where(strict_lower, g_diff, jnp.float32(0.0))), jnp.float32(0.0)
        )
        rel_causal = jnp.where(
            causal_lower, jnp.exp(jnp.where(causal_lower, g_diff, jnp.float32(0.0))), jnp.float32(0.0)
        )

        kk = jnp.einsum("bhid,bhjd->bhij", k_c, k_c, preferred_element_type=jnp.float32)
        t_mat = beta_c[..., :, None] * rel_strict * kk

        t2 = t_mat @ t_mat
        t4 = t2 @ t2
        t8 = t4 @ t4
        m_mat = (((eye - t_mat) @ (eye + t2)) @ (eye + t4)) @ (eye + t8)
        m_c = m_mat.astype(compute_dtype)

        u = jnp.einsum(
            "bhij,bhjd->bhid", m_c, (beta_c[..., None] * v_c.astype(jnp.float32)).astype(compute_dtype),
            preferred_element_type=jnp.float32,
        )
        w = jnp.einsum(
            "bhij,bhjd->bhid",
            m_c,
            ((beta_c * gamma)[..., None] * k_c.astype(jnp.float32)).astype(compute_dtype),
            preferred_element_type=jnp.float32,
        )
        s_in_c = s_in.astype(compute_dtype)
        delta = u - jnp.einsum("bhid,bhvd->bhiv", w.astype(compute_dtype), s_in_c, preferred_element_type=jnp.float32)
        delta_c = delta.astype(compute_dtype)

        qk_causal = (
            jnp.einsum("bhid,bhjd->bhij", q_c, k_c, preferred_element_type=jnp.float32) * rel_causal
        ).astype(compute_dtype)
        q_scaled = (gamma[..., None] * q_c.astype(jnp.float32)).astype(compute_dtype)
        o_c = (
            jnp.einsum("bhid,bhvd->bhiv", q_scaled, s_in_c, preferred_element_type=jnp.float32)
            + jnp.einsum("bhij,bhjv->bhiv", qk_causal, delta_c, preferred_element_type=jnp.float32)
        ).astype(compute_dtype)

        tail_decay = jnp.exp(g[..., -1:] - g)
        k_tail = (tail_decay[..., None] * k_c.astype(jnp.float32)).astype(compute_dtype)
        s_out = (
            gamma[..., -1, None, None] * s_in
            + jnp.einsum("bhiv,bhik->bhvk", delta_c, k_tail, preferred_element_type=jnp.float32)
        )
        return s_out, o_c

    if s_init is None:
        s0 = jnp.zeros((bsz, num_heads, head_dim, head_dim), dtype=jnp.float32)
    else:
        s0 = s_init.astype(jnp.float32)

    s_final, o_chunks = jax.lax.scan(chunk_step, s0, (q_chunks, k_chunks, v_chunks, la_chunks, b_chunks))
    outputs = o_chunks.transpose(1, 0, 3, 2, 4).reshape(bsz, seq_len + pad_len, num_heads, head_dim)[:, :seq_len]
    outputs = jnp.where(valid_b[:, :, None, None], outputs, zero_c)
    return outputs, s_final


def gated_deltanet_chunked_state_only(
    k_hat: jax.Array,
    v: jax.Array,
    log_alpha: jax.Array,
    beta: jax.Array,
    valid: jax.Array,
    s_init: jax.Array | None = None,
) -> jax.Array:
    """State-only WY chunked Gated DeltaNet returning only `s_final` `(B, H, D, D)` in float32.

    Used by the final DeltaNet layer where per-token `x_seq` is not consumed downstream,
    skipping all query projections, `qk_causal`, and `o_chunks` buffer traffic.
    """
    bsz, seq_len, num_heads, head_dim = k_hat.shape
    pad_len = (-seq_len) % CHUNK_SIZE
    valid_b = valid.astype(jnp.bool_)
    compute_dtype = v.dtype

    zero_c = jnp.zeros((), dtype=compute_dtype)
    k_c_all = jnp.where(valid_b[:, :, None, None], k_hat.astype(compute_dtype), zero_c)
    v_c_all = jnp.where(valid_b[:, :, None, None], v.astype(compute_dtype), zero_c)
    log_a_f = jnp.where(valid_b[:, :, None], log_alpha.astype(jnp.float32), jnp.float32(0.0))
    beta_f = jnp.where(valid_b[:, :, None], beta.astype(jnp.float32), jnp.float32(0.0))

    if pad_len > 0:
        k_c_all = jnp.pad(k_c_all, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        v_c_all = jnp.pad(v_c_all, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        log_a_f = jnp.pad(log_a_f, ((0, 0), (0, pad_len), (0, 0)))
        beta_f = jnp.pad(beta_f, ((0, 0), (0, pad_len), (0, 0)))

    num_chunks = (seq_len + pad_len) // CHUNK_SIZE
    k_chunks = k_c_all.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads, head_dim).transpose(1, 0, 3, 2, 4)
    v_chunks = v_c_all.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads, head_dim).transpose(1, 0, 3, 2, 4)
    la_chunks = log_a_f.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads).transpose(1, 0, 3, 2)
    b_chunks = beta_f.reshape(bsz, num_chunks, CHUNK_SIZE, num_heads).transpose(1, 0, 3, 2)

    strict_lower = jnp.tril(jnp.ones((CHUNK_SIZE, CHUNK_SIZE), dtype=jnp.bool_), k=-1)
    eye = jnp.eye(CHUNK_SIZE, dtype=jnp.float32)

    @jax.checkpoint
    def chunk_step(
        s_in: jax.Array,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, None]:
        k_c, v_c, log_alpha_c, beta_c = inputs
        g = jnp.cumsum(log_alpha_c, axis=-1)
        gamma = jnp.exp(g)

        g_diff = g[..., :, None] - g[..., None, :]
        rel_strict = jnp.where(
            strict_lower, jnp.exp(jnp.where(strict_lower, g_diff, jnp.float32(0.0))), jnp.float32(0.0)
        )

        kk = jnp.einsum("bhid,bhjd->bhij", k_c, k_c, preferred_element_type=jnp.float32)
        t_mat = beta_c[..., :, None] * rel_strict * kk

        t2 = t_mat @ t_mat
        t4 = t2 @ t2
        t8 = t4 @ t4
        m_mat = (((eye - t_mat) @ (eye + t2)) @ (eye + t4)) @ (eye + t8)
        m_c = m_mat.astype(compute_dtype)

        u = jnp.einsum(
            "bhij,bhjd->bhid", m_c, (beta_c[..., None] * v_c.astype(jnp.float32)).astype(compute_dtype),
            preferred_element_type=jnp.float32,
        )
        w = jnp.einsum(
            "bhij,bhjd->bhid",
            m_c,
            ((beta_c * gamma)[..., None] * k_c.astype(jnp.float32)).astype(compute_dtype),
            preferred_element_type=jnp.float32,
        )
        delta_c = (
            u - jnp.einsum("bhid,bhvd->bhiv", w.astype(compute_dtype), s_in.astype(compute_dtype), preferred_element_type=jnp.float32)
        ).astype(compute_dtype)

        tail_decay = jnp.exp(g[..., -1:] - g)
        k_tail = (tail_decay[..., None] * k_c.astype(jnp.float32)).astype(compute_dtype)
        s_out = (
            gamma[..., -1, None, None] * s_in
            + jnp.einsum("bhiv,bhik->bhvk", delta_c, k_tail, preferred_element_type=jnp.float32)
        )
        return s_out, None

    if s_init is None:
        s0 = jnp.zeros((bsz, num_heads, head_dim, head_dim), dtype=jnp.float32)
    else:
        s0 = s_init.astype(jnp.float32)

    s_final, _ = jax.lax.scan(chunk_step, s0, (k_chunks, v_chunks, la_chunks, b_chunks))
    return s_final


def _causal_depthwise_conv3(
    x: jax.Array,
    valid: jax.Array,
    kernel: jax.Array,
    bias: jax.Array,
) -> jax.Array:
    """Strictly causal width-3 depthwise 1D convolution masked by `valid`."""
    x_masked = jnp.where(valid[:, :, None], x, jnp.zeros((), dtype=x.dtype))
    padded = jnp.pad(x_masked, ((0, 0), (2, 0), (0, 0)))
    k = kernel.astype(x.dtype)
    b = bias.astype(x.dtype)
    out = padded[:, :-2] * k[0] + padded[:, 1:-1] * k[1] + padded[:, 2:] * k[2] + b
    return jnp.where(valid[:, :, None], out, jnp.zeros((), dtype=x.dtype))


class ActionHistoryEmbedder(nn.Module):
    """Embed the latest `DELTANET_WINDOW=128` relative-seat round actions into `(B, 128, dim)` + `valid`."""

    dim: int
    dtype: DTypeLike = jnp.float32

    @nn.compact
    def __call__(self, action_history: jax.Array) -> tuple[jax.Array, jax.Array]:
        bsz = action_history.shape[0]
        raw_act = action_history[:, 1, :].astype(jnp.int32)
        round_step = (raw_act >= 0).sum(axis=-1).astype(jnp.int32)
        start = jnp.maximum(round_step - DELTANET_WINDOW, jnp.int32(0))
        pos_raw = start[:, None] + jnp.arange(DELTANET_WINDOW, dtype=jnp.int32)[None, :]
        idx = jnp.minimum(pos_raw, MAX_ROUND_EVENTS - 1)
        b_idx = jnp.arange(bsz, dtype=jnp.int32)[:, None]

        rel_player = action_history[b_idx, 0, idx].astype(jnp.int32)  # -1..3
        act = action_history[b_idx, 1, idx].astype(jnp.int32)  # -1..86
        tsumo = action_history[b_idx, 2, idx].astype(jnp.int32)  # -1, 0, 1
        valid = (pos_raw < round_step[:, None]) & (act >= 0)

        act_idx = jnp.where(valid, jnp.clip(act, 0, 86), 87)
        player_idx = jnp.where(valid, jnp.clip(rel_player, 0, 3), 4)
        tsumo_idx = jnp.clip(tsumo + 1, 0, 2)

        # Shared structured tile-type index for discards (0..36) and self-kans (37..70).
        is_discard_act = (act >= 0) & (act <= 36)
        is_self_kan_act = (act >= 37) & (act <= 70)
        discard_tile = jnp.where(act >= 34, 9 * (act - 34) + 4, act)
        tile_idx = jnp.where(
            is_discard_act,
            jnp.clip(discard_tile, 0, 33),
            jnp.where(is_self_kan_act, jnp.clip(act - 37, 0, 33), 34),
        )
        is_red_idx = ((act >= 34) & (act <= 36)).astype(jnp.int32)

        h = fused_one_hot_embed(
            [
                OneHotEmbed(88, self.dim, dtype=self.dtype, name="act_embed")(act_idx),
                OneHotEmbed(35, self.dim, dtype=self.dtype, name="tile_embed")(tile_idx),
                OneHotEmbed(5, self.dim, dtype=self.dtype, name="player_embed")(player_idx),
                OneHotEmbed(3, self.dim, dtype=self.dtype, name="tsumo_embed")(tsumo_idx),
                OneHotEmbed(MAX_ROUND_EVENTS, self.dim, dtype=self.dtype, name="pos_embed")(idx),
                OneHotEmbed(2, self.dim, dtype=self.dtype, name="red_embed")(is_red_idx),
            ]
        )
        h = RMSNorm(dtype=self.dtype, name="in_norm")(h)
        h = jnp.where(valid[:, :, None], h, jnp.zeros((), dtype=self.dtype))
        return h, valid


class GatedDeltaNetBlock(nn.Module):
    """Single Gated DeltaNet block: causal conv + WY chunked DeltaNet (+ optional FFN when non-final)."""

    dim: int
    heads: int
    dtype: DTypeLike = jnp.float32
    emit_seq_output: bool = True

    @nn.compact
    def __call__(self, x: jax.Array, valid: jax.Array) -> tuple[jax.Array, jax.Array]:
        bsz, seq_len, _ = x.shape
        head_dim = self.dim // self.heads

        h = RMSNorm(dtype=self.dtype, name="attn_norm")(x)
        k_raw = nn.Dense(self.dim, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="k_proj")(h)
        v_raw = nn.Dense(self.dim, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="v_proj")(h)

        k_conv_w = self.param("k_conv_w", nn.initializers.normal(0.02), (3, self.dim))
        k_conv_b = self.param("k_conv_b", nn.initializers.zeros, (self.dim,))
        v_conv_w = self.param("v_conv_w", nn.initializers.normal(0.02), (3, self.dim))
        v_conv_b = self.param("v_conv_b", nn.initializers.zeros, (self.dim,))

        k_act = jax.nn.silu(_causal_depthwise_conv3(k_raw, valid, k_conv_w, k_conv_b))
        v_act = jax.nn.silu(_causal_depthwise_conv3(v_raw, valid, v_conv_w, v_conv_b))

        k_f = k_act.reshape(bsz, seq_len, self.heads, head_dim).astype(jnp.float32)
        k_hat = (k_f * jax.lax.rsqrt(jnp.sum(jnp.square(k_f), axis=-1, keepdims=True) + 1e-6)).astype(self.dtype)
        v_t = v_act.reshape(bsz, seq_len, self.heads, head_dim)

        # Bias=-3.0 -> softplus(-3.0) ≈ 0.0486 -> initial alpha = exp(-0.0486) ≈ 0.953.
        h_f32 = h.astype(jnp.float32)
        log_alpha = -jax.nn.softplus(
            nn.Dense(
                self.heads,
                kernel_init=orthogonal(0.1),
                bias_init=nn.initializers.constant(-3.0),
                dtype=jnp.float32,
                name="alpha_proj",
            )(h_f32)
        )
        beta = jax.nn.sigmoid(
            nn.Dense(
                self.heads,
                kernel_init=orthogonal(0.1),
                bias_init=nn.initializers.zeros,
                dtype=jnp.float32,
                name="beta_proj",
            )(h_f32)
        )

        if not self.emit_seq_output:
            s_final = gated_deltanet_chunked_state_only(k_hat, v_t, log_alpha, beta, valid)
            return x, s_final

        q_raw = nn.Dense(self.dim, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="q_proj")(h)
        q_conv_w = self.param("q_conv_w", nn.initializers.normal(0.02), (3, self.dim))
        q_conv_b = self.param("q_conv_b", nn.initializers.zeros, (self.dim,))
        q_act = jax.nn.silu(_causal_depthwise_conv3(q_raw, valid, q_conv_w, q_conv_b))
        q_f = q_act.reshape(bsz, seq_len, self.heads, head_dim).astype(jnp.float32)
        q_hat = (
            q_f * jax.lax.rsqrt(jnp.sum(jnp.square(q_f), axis=-1, keepdims=True) + 1e-6) * (head_dim**-0.5)
        ).astype(self.dtype)

        g_out = jax.nn.silu(
            nn.Dense(self.dim, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="g_proj")(h)
        )

        o_seq, s_final = gated_deltanet_chunked(q_hat, k_hat, v_t, log_alpha, beta, valid)
        o_norm = RMSNorm(dtype=self.dtype, name="head_out_norm")(o_seq.astype(self.dtype))
        o_flat = o_norm.reshape(bsz, seq_len, self.dim) * g_out
        o_proj = nn.Dense(self.dim, use_bias=False, kernel_init=orthogonal(1.0), dtype=self.dtype, name="o_proj")(
            o_flat
        )
        x = x + jnp.where(valid[:, :, None], o_proj, jnp.zeros((), dtype=self.dtype))

        ffn_out = SwiGLUFFN(self.dim, dtype=self.dtype, name="ffn")(RMSNorm(dtype=self.dtype, name="ffn_norm")(x))
        x = x + jnp.where(valid[:, :, None], ffn_out, jnp.zeros((), dtype=self.dtype))
        return x, s_final


class HybridDeltaNetTrunk(nn.Module):
    """Gated DeltaNet sequence memory read out via 34 tile queries into a TileConv ResNet."""

    channels: int = 288
    blocks: int = 8
    deltanet_layers: int = 2
    deltanet_dim: int = 128
    deltanet_heads: int = 4
    deltanet_tile_dim: int = 64
    dtype: DTypeLike = jnp.bfloat16

    @nn.compact
    def __call__(self, actor_in: Mapping[str, jax.Array]) -> jax.Array:
        tiles = actor_in["tiles"].astype(self.dtype)  # (B, 34, 313)
        action_history = actor_in["action_history"]  # (B, 3, 200)
        bsz = tiles.shape[0]
        head_dim = self.deltanet_dim // self.deltanet_heads

        x_seq, valid = ActionHistoryEmbedder(self.deltanet_dim, dtype=self.dtype, name="HistoryEmbedder")(
            action_history
        )
        states: list[jax.Array] = []
        for idx in range(self.deltanet_layers):
            x_seq, s_final = GatedDeltaNetBlock(
                dim=self.deltanet_dim,
                heads=self.deltanet_heads,
                dtype=self.dtype,
                emit_seq_output=(idx < self.deltanet_layers - 1),
                name=f"DeltaNetBlock_{idx}",
            )(x_seq, valid)
            states.append(s_final)
        s_stack = jnp.stack(states, axis=0)  # (L_dn, B, H, D, D) float32

        # 34 learned tile-specific linear-attention queries reading from all DeltaNet KV memories.
        q_tile = self.param(
            "tile_kv_queries",
            nn.initializers.normal(0.02),
            (self.deltanet_layers, 34, self.deltanet_heads, head_dim),
        ).astype(jnp.float32)
        q_tile_hat = q_tile * jax.lax.rsqrt(jnp.sum(jnp.square(q_tile), axis=-1, keepdims=True) + 1e-6)
        tile_read = jnp.einsum("lbhvk,lthk->btlhv", s_stack, q_tile_hat).reshape(
            bsz, 34, self.deltanet_layers * self.deltanet_dim
        )
        tile_ctx = jax.nn.silu(
            nn.Dense(self.deltanet_tile_dim, kernel_init=orthogonal(2**0.5), dtype=self.dtype, name="TileKVProj")(
                RMSNorm(dtype=self.dtype, name="TileKVNorm")(tile_read.astype(self.dtype))
            )
        )

        # Global table tempo/push-fold query broadcast across all 34 tiles.
        q_glob = self.param(
            "global_kv_query",
            nn.initializers.normal(0.02),
            (self.deltanet_layers, 1, self.deltanet_heads, head_dim),
        ).astype(jnp.float32)
        q_glob_hat = q_glob * jax.lax.rsqrt(jnp.sum(jnp.square(q_glob), axis=-1, keepdims=True) + 1e-6)
        glob_read = jnp.einsum("lbhvk,lthk->btlhv", s_stack, q_glob_hat).reshape(
            bsz, 1, self.deltanet_layers * self.deltanet_dim
        )
        glob_ctx = jax.nn.silu(
            nn.Dense(32, kernel_init=orthogonal(2**0.5), dtype=self.dtype, name="GlobalKVProj")(
                RMSNorm(dtype=self.dtype, name="GlobalKVNorm")(glob_read.astype(self.dtype))
            )
        )
        glob_tiled = jnp.broadcast_to(glob_ctx, (bsz, 34, 32))

        fused_tiles = jnp.concatenate([tiles, tile_ctx, glob_tiled], axis=-1)
        return ResNetBackbone(
            channels=self.channels,
            blocks=self.blocks,
            dtype=self.dtype,
            name="TileResNet",
        )(fused_tiles)


class HybridDeltaNetPolicyNet(nn.Module):
    """Actor-only view matching the public policy submodules of HybridDeltaNetActorCritic."""

    num_actions: int
    channels: int = 288
    blocks: int = 8
    deltanet_layers: int = 2
    deltanet_dim: int = 128
    deltanet_heads: int = 4
    deltanet_tile_dim: int = 64
    dtype: DTypeLike = jnp.float32
    pass_bias: float = 0.0
    win_bias: float = 0.0
    riichi_bias: float = 0.0

    @nn.compact
    def __call__(self, actor_in: Mapping[str, jax.Array]) -> jax.Array:
        h_pub = HybridDeltaNetTrunk(
            channels=self.channels,
            blocks=self.blocks,
            deltanet_layers=self.deltanet_layers,
            deltanet_dim=self.deltanet_dim,
            deltanet_heads=self.deltanet_heads,
            deltanet_tile_dim=self.deltanet_tile_dim,
            dtype=self.dtype,
            name="PublicTrunk",
        )(actor_in)
        p = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5), name="PolicyDense_0")(h_pub))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        return nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init, name="PolicyDense_1")(p)


class HybridDeltaNetActorCritic(nn.Module):
    """Route 2 Actor-Critic supporting `fused_oracle` (with oracle_dropout) and `shared`."""

    num_actions: int
    num_bins: int = 193
    critic_mode: str = "fused_oracle"
    channels: int = 288
    blocks: int = 8
    deltanet_layers: int = 2
    deltanet_dim: int = 128
    deltanet_heads: int = 4
    deltanet_tile_dim: int = 64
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
        actor_in: Mapping[str, jax.Array],
        oracle_extra: jax.Array,
        deterministic: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        h_pub = HybridDeltaNetTrunk(
            channels=self.channels,
            blocks=self.blocks,
            deltanet_layers=self.deltanet_layers,
            deltanet_dim=self.deltanet_dim,
            deltanet_heads=self.deltanet_heads,
            deltanet_tile_dim=self.deltanet_tile_dim,
            dtype=self.dtype,
            name="PublicTrunk",
        )(actor_in)

        p = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5), name="PolicyDense_0")(h_pub))
        bias_init = make_policy_bias_init(
            self.num_actions,
            pass_bias=self.pass_bias,
            win_bias=self.win_bias,
            riichi_bias=self.riichi_bias,
        )
        logits = nn.Dense(self.num_actions, kernel_init=orthogonal(0.01), bias_init=bias_init, name="PolicyDense_1")(p)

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

            h_oracle = OracleEncoder(
                channels=self.oracle_channels,
                blocks=self.oracle_blocks,
                dtype=self.dtype,
                name="OracleEncoder_0",
            )(oracle_in)
            v_in = jnp.concatenate([h_pub, h_oracle], axis=-1)
        else:
            v_in = h_pub

        v = nn.relu(nn.Dense(512, kernel_init=orthogonal(2**0.5), name="ValueDense_0")(v_in))
        value_logits = nn.Dense(self.num_bins, kernel_init=orthogonal(0.01), name="ValueDense_1")(v)
        return logits, value_logits
