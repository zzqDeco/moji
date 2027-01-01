"""Tests for Route 2 (Chunkwise Gated DeltaNet + TileConv Hybrid)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import mahjax
import numpy as np

from moji.checkpoint import load_actor_inference_fn, load_params_for_resume
from moji.config import build_config, validate_for_devices
from moji.deltanet import gated_deltanet_chunked, gated_deltanet_recurrent_step
from moji.evaluate import evaluate_duplicate, load_agent
from moji.features import (
    COMPACT_PUBLIC_CHANNELS,
    extract_compact_public_features,
    extract_oracle_extra,
)
from moji.network import build_models
from moji.train import train


def test_deltanet_chunked_matches_recurrent_step_and_padding_invariance():
    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    bsz, seq_len, heads, dim = 3, 200, 4, 16

    q_raw = jax.random.normal(k1, (bsz, seq_len, heads, dim), dtype=jnp.float32)
    k_raw = jax.random.normal(k2, (bsz, seq_len, heads, dim), dtype=jnp.float32)
    q_hat = q_raw * jax.lax.rsqrt(jnp.sum(q_raw**2, axis=-1, keepdims=True) + 1e-6) * (dim**-0.5)
    k_hat = k_raw * jax.lax.rsqrt(jnp.sum(k_raw**2, axis=-1, keepdims=True) + 1e-6)
    v = jax.random.normal(k3, (bsz, seq_len, heads, dim), dtype=jnp.float32)
    # Include both gentle and strong negative log-decays (down to -15) to test numerical safety.
    log_alpha = -jax.random.uniform(k4, (bsz, seq_len, heads), minval=0.01, maxval=15.0, dtype=jnp.float32)
    beta = jax.random.uniform(k5, (bsz, seq_len, heads), minval=0.05, maxval=0.95, dtype=jnp.float32)

    lengths = jnp.array([0, 37, 145], dtype=jnp.int32)
    valid = jnp.arange(seq_len)[None, :] < lengths[:, None]

    out_chunked, s_chunked = gated_deltanet_chunked(q_hat, k_hat, v, log_alpha, beta, valid)

    # Exact sequential O(1) recurrent reference scan.
    def seq_step(s_prev, step_in):
        q_t, k_t, v_t, la_t, b_t, val_t = step_in
        return gated_deltanet_recurrent_step(s_prev, q_t, k_t, v_t, la_t, b_t, val_t)

    s0 = jnp.zeros((bsz, heads, dim, dim), dtype=jnp.float32)
    scan_inputs = (
        jnp.swapaxes(q_hat, 0, 1),
        jnp.swapaxes(k_hat, 0, 1),
        jnp.swapaxes(v, 0, 1),
        jnp.swapaxes(log_alpha, 0, 1),
        jnp.swapaxes(beta, 0, 1),
        jnp.swapaxes(valid, 0, 1),
    )
    s_ref, out_ref_t = jax.lax.scan(seq_step, s0, scan_inputs)
    out_ref = jnp.swapaxes(out_ref_t, 0, 1)

    assert jnp.all(jnp.isfinite(out_chunked))
    assert jnp.all(jnp.isfinite(s_chunked))
    np.testing.assert_allclose(np.asarray(out_chunked), np.asarray(out_ref), atol=1e-4)
    np.testing.assert_allclose(np.asarray(s_chunked), np.asarray(s_ref), atol=1e-4)

    # Extending with extra invalid padding slots must leave s_final unchanged.
    extra = 24
    _, s_padded = gated_deltanet_chunked(
        jnp.pad(q_hat, ((0, 0), (0, extra), (0, 0), (0, 0))),
        jnp.pad(k_hat, ((0, 0), (0, extra), (0, 0), (0, 0))),
        jnp.pad(v, ((0, 0), (0, extra), (0, 0), (0, 0))),
        jnp.pad(log_alpha, ((0, 0), (0, extra), (0, 0)), constant_values=-5.0),
        jnp.pad(beta, ((0, 0), (0, extra), (0, 0)), constant_values=0.5),
        jnp.pad(valid, ((0, 0), (0, extra)), constant_values=False),
    )
    np.testing.assert_allclose(np.asarray(s_chunked), np.asarray(s_padded), atol=1e-6)

    # Verify gradients are finite even under strong decay.
    def loss_fn(q_in, k_in, v_in, la_in, b_in):
        o, s = gated_deltanet_chunked(q_in, k_in, v_in, la_in, b_in, valid)
        return jnp.sum(o**2) + jnp.sum(s**2)

    grads = jax.grad(loss_fn, argnums=(0, 1, 2, 3, 4))(q_hat, k_hat, v, log_alpha, beta)
    for g in grads:
        assert jnp.all(jnp.isfinite(g))


def test_deltanet_zero_leakage_actor_equivalence_and_dropout():
    cfg_g4 = build_config("colab_g4_deltanet")
    validate_for_devices(cfg_g4, 1)

    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    state = env.init(jax.random.PRNGKey(3))
    priv_obs = env.observe_privileged(state)
    pub_obs = env.observe(state)

    compact_pub = extract_compact_public_features(pub_obs)
    compact_priv = extract_compact_public_features(priv_obs)
    assert compact_pub.shape == (34, COMPACT_PUBLIC_CHANNELS)
    np.testing.assert_array_equal(np.asarray(compact_pub), np.asarray(compact_priv))

    tampered = dict(priv_obs)
    tampered["others_hand"] = jnp.zeros_like(priv_obs["others_hand"])
    tampered["others_is_red"] = ~priv_obs["others_is_red"]
    np.testing.assert_array_equal(np.asarray(compact_priv), np.asarray(extract_compact_public_features(tampered)))

    cfg = build_config(
        preset="smoke_deltanet",
        overrides={
            "critic_mode": "fused_oracle",
            "oracle_dropout": 0.5,
            "channels": 16,
            "blocks": 1,
            "deltanet_dim": 16,
            "deltanet_heads": 2,
            "deltanet_tile_dim": 8,
            "oracle_channels": 16,
            "oracle_blocks": 1,
        },
    )
    models = build_models(cfg, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(11))
    actor_params = models.extract_actor_params(params)

    obs_batch = jax.tree.map(lambda x: jnp.stack([x, x], axis=0), priv_obs)
    actor_in, critic_in = models.extract_train_inputs(obs_batch, jnp.float32)

    actor_logits = models.apply_actor(actor_params, actor_in)
    det_logits, det_val = models.apply_both(params, actor_in, critic_in, None, True)
    np.testing.assert_allclose(np.asarray(actor_logits), np.asarray(det_logits), atol=1e-5)

    # Mutating oracle_extra must have zero effect on policy logits while changing value logits.
    tampered_extra = jnp.zeros_like(critic_in)
    t_logits, t_val = models.apply_both(params, actor_in, tampered_extra, None, True)
    np.testing.assert_array_equal(np.asarray(det_logits), np.asarray(t_logits))
    assert not np.array_equal(np.asarray(det_val), np.asarray(t_val))

    # Different dropout keys change critic value logits while preserving policy logits.
    big_obs = jax.tree.map(lambda x: jnp.repeat(x[None], 16, axis=0), priv_obs)
    big_in, big_extra = models.extract_train_inputs(big_obs, jnp.float32)
    assert big_extra.shape == (16, 34, extract_oracle_extra(priv_obs).shape[-1])
    l_a, v_a = models.apply_both(params, big_in, big_extra, jax.random.PRNGKey(101), False)
    l_b, v_b = models.apply_both(params, big_in, big_extra, jax.random.PRNGKey(202), False)
    np.testing.assert_array_equal(np.asarray(l_a), np.asarray(l_b))
    assert not np.array_equal(np.asarray(v_a), np.asarray(v_b))


def test_smoke_train_deltanet_resume_eval_and_ui(tmp_path: Path):
    ckpt_dir = tmp_path / "deltanet_ckpts"
    cfg = build_config(
        preset="smoke_deltanet",
        overrides={
            "channels": 16,
            "blocks": 1,
            "deltanet_dim": 16,
            "deltanet_heads": 2,
            "deltanet_tile_dim": 8,
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "num_envs": 4,
            "num_steps": 8,
            "minibatch_size": 16,
            "microbatch_size": 4,
            "num_updates": 2,
            "save_interval": 2,
            "eval_interval": 0,
            "pool_fraction": 0.5,
            "pool_snapshot_interval": 1,
            "checkpoint_dir": str(ckpt_dir),
        },
    )
    train(cfg)

    full_ckpt = ckpt_dir / "ckpt_000002.msgpack"
    actor_ckpt = ckpt_dir / "actor_latest.msgpack"
    assert full_ckpt.exists()
    assert actor_ckpt.exists()

    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    models = build_models(cfg, env.num_actions, dtype=jnp.float32)
    fresh = models.init_params(jax.random.PRNGKey(99))
    _, step_full, mode_full = load_params_for_resume(full_ckpt, fresh, cfg.critic_mode)
    assert mode_full == "full_resume"
    assert step_full == 2
    transferred, step_tr, mode_tr = load_params_for_resume(actor_ckpt, fresh, cfg.critic_mode)
    assert mode_tr == "actor_transfer"
    assert step_tr == 0
    np.testing.assert_array_equal(
        np.asarray(transferred["params"]["ValueDense_1"]["kernel"]),
        np.asarray(fresh["params"]["ValueDense_1"]["kernel"]),
    )

    focal_fn, focal_obs, _ = load_agent(str(actor_ckpt), "red_4p")
    opp_fn, opp_obs, _ = load_agent("random", "red_4p")
    res = evaluate_duplicate(
        env,
        focal_fn,
        focal_obs,
        opp_fn,
        opp_obs,
        num_seeds=1,
        batch_seeds=1,
        seed=123,
        max_steps=256,
    )
    assert res.total_games == 4
    assert np.isfinite(res.points_mean)
    assert abs(sum(res.place_rates) - 1.0) < 1e-6

    _, act_fn, meta = load_actor_inference_fn(actor_ckpt, env_id="red_4p")
    assert meta["arch"] == "hybrid_deltanet"
    state = env.init(jax.random.PRNGKey(0))
    action = int(act_fn(state, jax.random.PRNGKey(1)))
    assert bool(state.legal_action_mask[action])
