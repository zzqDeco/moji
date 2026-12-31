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
    PUBLIC_CHANNELS,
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
