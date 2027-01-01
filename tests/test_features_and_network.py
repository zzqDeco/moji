"""Unit tests for feature extraction (zero-leakage & oracle) and network initialization."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import mahjax
import numpy as np
from mahjax import Action

from moji.config import build_config
from moji.features import (
    ORACLE_CHANNELS,
    ORACLE_EXTRA_CHANNELS,
    PUBLIC_CHANNELS,
    extract_oracle_extra,
    extract_oracle_features,
    extract_public_features,
)
from moji.network import build_models


def test_public_features_shape_and_zero_leakage():
    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    state = env.init(jax.random.PRNGKey(0))
    priv_obs = env.observe_privileged(state)
    pub_obs = env.observe(state)

    pub_from_pub = extract_public_features(pub_obs)
    pub_from_priv = extract_public_features(priv_obs)

    assert pub_from_pub.shape == (34, PUBLIC_CHANNELS)
    assert pub_from_pub.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(pub_from_pub))
    np.testing.assert_allclose(np.asarray(pub_from_pub), np.asarray(pub_from_priv), atol=0.0)

    # Mutating opponents' concealed hands MUST have zero effect on public features.
    tampered = dict(priv_obs)
    tampered["others_hand"] = jnp.zeros_like(priv_obs["others_hand"])
    tampered["others_is_red"] = ~priv_obs["others_is_red"]
    pub_from_tampered = extract_public_features(tampered)
    np.testing.assert_array_equal(np.asarray(pub_from_priv), np.asarray(pub_from_tampered))


def test_oracle_features_shape_and_sensitivity():
    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    state = env.init(jax.random.PRNGKey(1))
    priv_obs = env.observe_privileged(state)

    oracle_x = extract_oracle_features(priv_obs)
    assert oracle_x.shape == (34, ORACLE_CHANNELS)
    assert oracle_x.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(oracle_x))

    # First 889 channels must match public features exactly.
    pub_x = extract_public_features(priv_obs)
    np.testing.assert_array_equal(np.asarray(oracle_x[:, :PUBLIC_CHANNELS]), np.asarray(pub_x))

    # Changing others_hand must change the oracle extra channels.
    tampered = dict(priv_obs)
    tampered["others_hand"] = jnp.zeros_like(priv_obs["others_hand"])
    oracle_tampered = extract_oracle_features(tampered)
    assert not np.array_equal(
        np.asarray(oracle_x[:, PUBLIC_CHANNELS:]),
        np.asarray(oracle_tampered[:, PUBLIC_CHANNELS:]),
    )


def test_cold_start_policy_bias_init_oracle_and_shared():
    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    for critic_mode in ("oracle", "shared"):
        cfg = build_config(
            preset="smoke",
            overrides={
                "critic_mode": critic_mode,
                "init_pass_bias": 1.5,
                "init_win_bias": 2.0,
                "init_riichi_bias": 0.5,
            },
        )
        models = build_models(cfg, env.num_actions, dtype=jnp.float32)
        params = models.init_params(jax.random.PRNGKey(7))
        actor_params = models.extract_actor_params(params)

        if critic_mode == "oracle":
            bias = actor_params["params"]["Dense_1"]["bias"]
        else:
            # SharedActorCritic policy head is Dense_1, value head is Dense_3.
            bias = actor_params["params"]["Dense_1"]["bias"]

        assert bias.shape == (env.num_actions,)
        assert float(bias[Action.PASS]) == 1.5
        assert float(bias[Action.TSUMO]) == 2.0
        assert float(bias[Action.RON]) == 2.0
        assert float(bias[Action.RIICHI]) == 0.5
        assert float(bias[0]) == 0.0


def test_bfloat16_features_and_fused_oracle_dropout():
    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    state = env.init(jax.random.PRNGKey(3))
    priv_obs = env.observe_privileged(state)

    pub_bf16 = extract_public_features(priv_obs, dtype=jnp.bfloat16)
    extra_bf16 = extract_oracle_extra(priv_obs, dtype=jnp.bfloat16)
    assert pub_bf16.shape == (34, PUBLIC_CHANNELS)
    assert pub_bf16.dtype == jnp.bfloat16
    assert extra_bf16.shape == (34, ORACLE_EXTRA_CHANNELS)
    assert extra_bf16.dtype == jnp.bfloat16

    cfg = build_config(
        preset="smoke",
        overrides={
            "critic_mode": "fused_oracle",
            "oracle_dropout": 0.5,
            "channels": 32,
            "blocks": 1,
            "oracle_channels": 16,
            "oracle_blocks": 1,
        },
    )
    models = build_models(cfg, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(9))
    actor_params = models.extract_actor_params(params)

    pub_batch = jnp.stack([extract_public_features(priv_obs), extract_public_features(priv_obs)], axis=0)
    extra_batch = jnp.stack([extract_oracle_extra(priv_obs), extract_oracle_extra(priv_obs)], axis=0)

    # Actor-only view must match fused policy logits identically.
    actor_logits = models.apply_actor(actor_params, pub_batch)
    det_logits_1, det_val_1 = models.apply_both(params, pub_batch, extra_batch, None, True)
    det_logits_2, det_val_2 = models.apply_both(params, pub_batch, extra_batch, None, True)
    np.testing.assert_allclose(np.asarray(actor_logits), np.asarray(det_logits_1), atol=1e-5)
    np.testing.assert_array_equal(np.asarray(det_val_1), np.asarray(det_val_2))

    # Mutating oracle_extra must have zero effect on policy logits.
    tampered_extra = jnp.zeros_like(extra_batch)
    t_logits, t_val = models.apply_both(params, pub_batch, tampered_extra, None, True)
    np.testing.assert_array_equal(np.asarray(det_logits_1), np.asarray(t_logits))
    assert not np.array_equal(np.asarray(det_val_1), np.asarray(t_val))

    # With oracle_dropout=0.5 and deterministic=False, different dropout keys should change critic values
    # on a large enough batch.
    big_pub = jnp.repeat(pub_batch[:1], 16, axis=0)
    big_extra = jnp.repeat(extra_batch[:1], 16, axis=0)
    _, d_val_a = models.apply_both(params, big_pub, big_extra, jax.random.PRNGKey(101), False)
    _, d_val_b = models.apply_both(params, big_pub, big_extra, jax.random.PRNGKey(202), False)
    assert not np.array_equal(np.asarray(d_val_a), np.asarray(d_val_b))
