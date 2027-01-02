"""Tests for Route 1 (KV-Cached & 2D-Masked Causal Sequence Transformer + Sequence Prefill PPO)."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import mahjax
import numpy as np
from mahjax import Action

from moji.checkpoint import load_actor_inference_fn, load_params_for_resume
from moji.config import build_config, validate_for_devices
from moji.evaluate import evaluate_duplicate, load_agent
from moji.features import (
    extract_compact_public_features,
    extract_oracle_extra,
    extract_round_header,
)
from moji.network import build_models
from moji.train import train
from moji.transformer import build_packed_round_sequence


def _rollout_single_env_obs(
    env,
    seed: int,
    num_steps: int,
    prefer_pass: bool = True,
) -> list[tuple[dict[str, jax.Array], int, int, bool]]:
    """Collect a real Mahjax trajectory returning `(priv_obs, round, honba, done)` tuples."""
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    state = env.init(init_key)
    out = []

    @jax.jit
    def _step(st, k):
        act_k, env_k = jax.random.split(k)
        obs = env.observe_privileged(st)
        rb_act = mahjax.rule_based_player(st, act_k).astype(jnp.int32)
        if prefer_pass:
            act = jnp.where(st.legal_action_mask[Action.PASS], jnp.int32(Action.PASS), rb_act)
        else:
            act = rb_act
        nxt = env.step(st, act, env_k)
        return obs, nxt, st.round_state.round, st.round_state.honba, nxt.terminated | nxt.truncated

    for _ in range(num_steps):
        key, sk = jax.random.split(key)
        obs, next_state, rnd, hnb, done = _step(state, sk)
        out.append((obs, int(rnd), int(hnb), bool(done)))
        if bool(done):
            key, rk = jax.random.split(key)
            state = env.init(rk)
        else:
            state = next_state
    return out


def test_transformer_three_way_equivalence_across_rounds_and_pass():
    """Verify KV-Cached Rollout == 2D-Masked Sequence Prefill == Stateless Single-Obs Eval."""
    env = mahjax.make("red_4p", round_mode="half", order_points=[350, 50, -150, -250])

    # Collect two real trajectories and slice the first mid-round (starting at round_step > 0)
    # followed by a brand-new round (round_step == 0) so we test:
    #   - mid-round prefix events (slots 0..199),
    #   - newly emitted events (+1 round_step),
    #   - PASS steps (round_step unchanged),
    #   - all 4 acting seats / seat_winds,
    #   - a kyoku boundary inside the same packed chunk.
    traj_a = _rollout_single_env_obs(env, seed=17, num_steps=22, prefer_pass=True)
    traj_b = _rollout_single_env_obs(env, seed=29, num_steps=14, prefer_pass=True)

    # Slice traj_a[6:22] (16 steps starting mid-round) + traj_b[:14] (14 steps of a fresh round) = 30 steps.
    # Also ensure at least one step repeats round_step (PASS or unchanged state) cleanly.
    mid_slice = traj_a[6:22]
    fresh_slice = traj_b[:14]
    combined = mid_slice + fresh_slice
    chunk_len = len(combined)  # 30

    obs_list = [item[0] for item in combined]
    new_round_flags = [False] * chunk_len
    for k in range(1, len(mid_slice)):
        prev_done = mid_slice[k - 1][3]
        new_round_flags[k] = prev_done or (mid_slice[k][1] != mid_slice[k - 1][1]) or (
            mid_slice[k][2] != mid_slice[k - 1][2]
        )
    # Explicit kyoku boundary between mid_slice and fresh_slice.
    new_round_flags[len(mid_slice)] = True
    for k in range(len(mid_slice) + 1, chunk_len):
        prev_done = combined[k - 1][3]
        new_round_flags[k] = prev_done or (combined[k][1] != combined[k - 1][1]) or (
            combined[k][2] != combined[k - 1][2]
        )

    # Sanity check: our test chunk genuinely starts mid-round and spans multiple rounds and seats.
    rsteps = [int((o["action_history"][1] >= 0).sum()) for o in obs_list]
    winds = [int(o["seat_wind"]) for o in obs_list]
    assert rsteps[0] > 0, "Expected mid-round prefix at chunk start"
    assert rsteps[len(mid_slice)] == 0, "Expected fresh round at boundary"
    assert len(set(winds)) >= 3, "Expected multiple seats acting in the chunk"

    cfg = build_config(
        preset="smoke_transformer",
        overrides={
            "d_model": 64,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "stem_channels": 32,
            "stem_blocks": 1,
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "oracle_dropout": 0.0,
        },
    )
    models = build_models(cfg, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(42))
    actor_params = models.extract_actor_params(params)
    handles = models.seq_handles
    assert handles is not None

    # Stack chunk tensors (C, ...).
    obs_stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *obs_list)
    tiles_c = jax.vmap(lambda o: extract_compact_public_features(o, dtype=jnp.float32))(obs_stacked)
    hdr_c = jax.vmap(extract_round_header)(obs_stacked)
    wind_c = obs_stacked["seat_wind"].astype(jnp.int32)
    ah_c = obs_stacked["action_history"]
    oracle_c = jax.vmap(lambda o: extract_oracle_extra(o, dtype=jnp.float32))(obs_stacked)
    new_rnd_arr = jnp.array(new_round_flags, dtype=jnp.bool_)

    # --- Path 1: Incremental KV-Cached Rollout ---
    kv_cache, cache_len = handles.prefill_cache(params, ah_c[0:1], hdr_c[0:1], wind_c[0:1])
    kv_logits_list = []
    kv_values_list = []
    for k in range(chunk_len):
        if new_round_flags[k]:
            cache_len = jnp.zeros_like(cache_len)
        rstep_k = (ah_c[k : k + 1, 1, :] >= 0).sum(axis=-1).astype(jnp.int32)
        has_new = rstep_k > cache_len
        pos = jnp.maximum(rstep_k - 1, jnp.int32(0))[0]
        ev_act = ah_c[k : k + 1, 1, pos].astype(jnp.int32)
        ev_wind = jnp.mod(ah_c[k : k + 1, 0, pos].astype(jnp.int32) + wind_c[k : k + 1], 4)
        ev_tsumo = ah_c[k : k + 1, 2, pos].astype(jnp.int32)

        lg, vl, kv_cache, cache_len = handles.step_cache_and_query(
            params,
            kv_cache,
            cache_len,
            has_new,
            ev_act,
            ev_wind,
            ev_tsumo,
            hdr_c[k : k + 1],
            tiles_c[k : k + 1],
            wind_c[k : k + 1],
            oracle_c[k : k + 1],
        )
        kv_logits_list.append(lg[0])
        kv_values_list.append(vl[0])
    logits_kv = jnp.stack(kv_logits_list, axis=0)
    values_kv = jnp.stack(kv_values_list, axis=0)

    # --- Path 2: 2D-Masked Packed Sequence Prefill ---
    packed = build_packed_round_sequence(ah_c, hdr_c, wind_c, new_rnd_arr)
    packed_b = jax.tree.map(lambda x: x[None], packed)
    logits_prefill_b, values_prefill_b = handles.forward_packed_chunk(
        params,
        tiles_c[None],
        packed_b,
        oracle_c[None],
        None,
        True,
    )
    logits_prefill = logits_prefill_b[0]
    values_prefill = values_prefill_b[0]

    # --- Path 3: Stateless Single-Observation Inference (eval / UI) ---
    actor_in_all = models.extract_actor_input(obs_stacked, jnp.float32)
    logits_stateless = models.apply_actor(actor_params, actor_in_all)

    assert jnp.all(jnp.isfinite(logits_kv))
    assert jnp.all(jnp.isfinite(logits_prefill))
    assert jnp.all(jnp.isfinite(logits_stateless))
    np.testing.assert_allclose(np.asarray(logits_kv), np.asarray(logits_prefill), atol=1e-4)
    np.testing.assert_allclose(np.asarray(values_kv), np.asarray(values_prefill), atol=1e-4)
    np.testing.assert_allclose(np.asarray(logits_kv), np.asarray(logits_stateless), atol=1e-4)


def test_transformer_zero_leakage_and_private_query_isolation():
    cfg_g4 = build_config("colab_g4_transformer")
    validate_for_devices(cfg_g4, 1)

    env = mahjax.make("red_4p", round_mode="half", order_points=[350, 50, -150, -250])
    traj = _rollout_single_env_obs(env, seed=5, num_steps=8, prefer_pass=False)
    obs_list = [item[0] for item in traj]
    obs_stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *obs_list)

    cfg = build_config(
        preset="smoke_transformer",
        overrides={
            "critic_mode": "fused_oracle",
            "oracle_dropout": 0.5,
            "d_model": 32,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "stem_channels": 16,
            "stem_blocks": 1,
            "oracle_channels": 16,
            "oracle_blocks": 1,
        },
    )
    models = build_models(cfg, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(13))
    handles = models.seq_handles

    tiles_c = jax.vmap(lambda o: extract_compact_public_features(o, dtype=jnp.float32))(obs_stacked)
    hdr_c = jax.vmap(extract_round_header)(obs_stacked)
    wind_c = obs_stacked["seat_wind"].astype(jnp.int32)
    ah_c = obs_stacked["action_history"]
    oracle_c = jax.vmap(lambda o: extract_oracle_extra(o, dtype=jnp.float32))(obs_stacked)
    new_rnd = jnp.zeros((8,), dtype=jnp.bool_)
    packed_b = jax.tree.map(lambda x: x[None], build_packed_round_sequence(ah_c, hdr_c, wind_c, new_rnd))

    base_logits, base_values = handles.forward_packed_chunk(params, tiles_c[None], packed_b, oracle_c[None], None, True)

    # 1. Perturbing private decision query 3 must have ZERO effect on any other step k != 3.
    tiles_perturbed = tiles_c.at[3].add(5.0)
    pert_logits, pert_values = handles.forward_packed_chunk(
        params, tiles_perturbed[None], packed_b, oracle_c[None], None, True
    )
    for k in range(8):
        if k == 3:
            assert not np.allclose(np.asarray(base_logits[0, k]), np.asarray(pert_logits[0, k]), atol=1e-4)
        else:
            np.testing.assert_allclose(np.asarray(base_logits[0, k]), np.asarray(pert_logits[0, k]), atol=1e-6)
            np.testing.assert_allclose(np.asarray(base_values[0, k]), np.asarray(pert_values[0, k]), atol=1e-6)

    # 2. Mutating oracle_extra must have ZERO effect on policy logits while changing value logits.
    zero_oracle = jnp.zeros_like(oracle_c)
    o_logits, o_values = handles.forward_packed_chunk(params, tiles_c[None], packed_b, zero_oracle[None], None, True)
    np.testing.assert_array_equal(np.asarray(base_logits), np.asarray(o_logits))
    assert not np.array_equal(np.asarray(base_values), np.asarray(o_values))

    # 3. Oracle dropout changes value logits across keys while leaving policy logits untouched.
    big_tiles = jnp.repeat(tiles_c[None], 4, axis=0)
    big_packed = jax.tree.map(lambda x: jnp.repeat(x, 4, axis=0), packed_b)
    big_oracle = jnp.repeat(oracle_c[None], 4, axis=0)
    l_a, v_a = handles.forward_packed_chunk(params, big_tiles, big_packed, big_oracle, jax.random.PRNGKey(101), False)
    l_b, v_b = handles.forward_packed_chunk(params, big_tiles, big_packed, big_oracle, jax.random.PRNGKey(202), False)
    np.testing.assert_array_equal(np.asarray(l_a), np.asarray(l_b))
    assert not np.array_equal(np.asarray(v_a), np.asarray(v_b))


def test_smoke_train_transformer_resume_eval_and_ui(tmp_path: Path):
    ckpt_dir = tmp_path / "transformer_ckpts"
    cfg = build_config(
        preset="smoke_transformer",
        overrides={
            "d_model": 32,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "stem_channels": 16,
            "stem_blocks": 1,
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "num_envs": 4,
            "num_steps": 8,
            "seq_chunk_len": 4,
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
    fresh = models.init_params(jax.random.PRNGKey(77))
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
    assert meta["arch"] == "seq_transformer"
    state = env.init(jax.random.PRNGKey(0))
    action = int(act_fn(state, jax.random.PRNGKey(1)))
    assert bool(state.legal_action_mask[action])


def test_transformer_v2_three_way_equivalence_and_zero_leakage():
    """Verify v2 (`tile_skip=True, tile_cross_attn=True`) 3-way equivalence (incl. round_step==0) & zero leakage."""
    env = mahjax.make("red_4p", round_mode="half", order_points=[350, 50, -150, -250])
    traj_a = _rollout_single_env_obs(env, seed=17, num_steps=22, prefer_pass=True)
    traj_b = _rollout_single_env_obs(env, seed=29, num_steps=14, prefer_pass=True)
    mid_slice = traj_a[6:22]
    fresh_slice = traj_b[:14]
    combined = mid_slice + fresh_slice
    chunk_len = len(combined)

    obs_list = [item[0] for item in combined]
    new_round_flags = [False] * chunk_len
    for k in range(1, len(mid_slice)):
        prev_done = mid_slice[k - 1][3]
        new_round_flags[k] = prev_done or (mid_slice[k][1] != mid_slice[k - 1][1]) or (
            mid_slice[k][2] != mid_slice[k - 1][2]
        )
    new_round_flags[len(mid_slice)] = True
    for k in range(len(mid_slice) + 1, chunk_len):
        prev_done = combined[k - 1][3]
        new_round_flags[k] = prev_done or (combined[k][1] != combined[k - 1][1]) or (
            combined[k][2] != combined[k - 1][2]
        )

    cfg = build_config(
        preset="smoke_transformer",
        overrides={
            "d_model": 64,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "stem_channels": 32,
            "stem_blocks": 2,
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "oracle_dropout": 0.0,
            "tile_skip": True,
            "tile_cross_attn": True,
        },
    )
    models = build_models(cfg, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(42))
    actor_params = models.extract_actor_params(params)
    handles = models.seq_handles
    assert handles is not None

    obs_stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *obs_list)
    tiles_c = jax.vmap(lambda o: extract_compact_public_features(o, dtype=jnp.float32))(obs_stacked)
    hdr_c = jax.vmap(extract_round_header)(obs_stacked)
    wind_c = obs_stacked["seat_wind"].astype(jnp.int32)
    ah_c = obs_stacked["action_history"]
    oracle_c = jax.vmap(lambda o: extract_oracle_extra(o, dtype=jnp.float32))(obs_stacked)
    new_rnd_arr = jnp.array(new_round_flags, dtype=jnp.bool_)

    # Path 1: Incremental KV-Cached Rollout (via encode_decision_inputs + step_cache_with_encoded)
    kv_cache, cache_len = handles.prefill_cache(params, ah_c[0:1], hdr_c[0:1], wind_c[0:1])
    kv_logits_list = []
    kv_values_list = []
    for k in range(chunk_len):
        if new_round_flags[k]:
            cache_len = jnp.zeros_like(cache_len)
        rstep_k = (ah_c[k : k + 1, 1, :] >= 0).sum(axis=-1).astype(jnp.int32)
        has_new = rstep_k > cache_len
        pos = jnp.maximum(rstep_k - 1, jnp.int32(0))[0]
        ev_act = ah_c[k : k + 1, 1, pos].astype(jnp.int32)
        ev_wind = jnp.mod(ah_c[k : k + 1, 0, pos].astype(jnp.int32) + wind_c[k : k + 1], 4)
        ev_tsumo = ah_c[k : k + 1, 2, pos].astype(jnp.int32)

        q_enc, h_ora = handles.encode_decision_inputs(params, tiles_c[k : k + 1], oracle_c[k : k + 1])
        lg, vl, kv_cache, cache_len = handles.step_cache_with_encoded(
            params,
            kv_cache,
            cache_len,
            has_new,
            ev_act,
            ev_wind,
            ev_tsumo,
            hdr_c[k : k + 1],
            q_enc,
            wind_c[k : k + 1],
            h_ora,
        )
        kv_logits_list.append(lg[0])
        kv_values_list.append(vl[0])
    logits_kv = jnp.stack(kv_logits_list, axis=0)
    values_kv = jnp.stack(kv_values_list, axis=0)

    # Path 2: 2D-Masked Packed Sequence Prefill
    packed_b = jax.tree.map(lambda x: x[None], build_packed_round_sequence(ah_c, hdr_c, wind_c, new_rnd_arr))
    logits_prefill_b, values_prefill_b = handles.forward_packed_chunk(
        params, tiles_c[None], packed_b, oracle_c[None], None, True
    )
    logits_prefill = logits_prefill_b[0]
    values_prefill = values_prefill_b[0]

    # Path 3: Stateless Single-Observation Eval
    actor_in_all = models.extract_actor_input(obs_stacked, jnp.float32)
    logits_stateless = models.apply_actor(actor_params, actor_in_all)

    assert jnp.all(jnp.isfinite(logits_kv))
    assert jnp.all(jnp.isfinite(logits_prefill))
    assert jnp.all(jnp.isfinite(logits_stateless))
    np.testing.assert_allclose(np.asarray(logits_kv), np.asarray(logits_prefill), atol=1e-4)
    np.testing.assert_allclose(np.asarray(values_kv), np.asarray(values_prefill), atol=1e-4)
    np.testing.assert_allclose(np.asarray(logits_kv), np.asarray(logits_stateless), atol=1e-4)

    # Private query isolation: perturbing step 3 tiles must NOT change any step k != 3.
    tiles_pert = tiles_c.at[3].add(5.0)
    pert_l, pert_v = handles.forward_packed_chunk(params, tiles_pert[None], packed_b, oracle_c[None], None, True)
    for k in range(chunk_len):
        if k == 3:
            assert not np.allclose(np.asarray(logits_prefill[k]), np.asarray(pert_l[0, k]), atol=1e-4)
        else:
            np.testing.assert_allclose(np.asarray(logits_prefill[k]), np.asarray(pert_l[0, k]), atol=1e-6)
            np.testing.assert_allclose(np.asarray(values_prefill[k]), np.asarray(pert_v[0, k]), atol=1e-6)

    # Zero Oracle leakage into policy logits.
    zero_l, zero_v = handles.forward_packed_chunk(
        params, tiles_c[None], packed_b, jnp.zeros_like(oracle_c)[None], None, True
    )
    np.testing.assert_array_equal(np.asarray(logits_prefill), np.asarray(zero_l[0]))
    assert not np.array_equal(np.asarray(values_prefill), np.asarray(zero_v[0]))


def test_transformer_v2_preset_and_checkpoint_roundtrip(tmp_path: Path):
    cfg_g4_v2 = build_config("colab_g4_transformer_v2")
    validate_for_devices(cfg_g4_v2, 1)
    assert cfg_g4_v2.tile_skip is True
    assert cfg_g4_v2.tile_cross_attn is True
    assert cfg_g4_v2.ent_schedule == "linear"
    assert cfg_g4_v2.minibatch_size == 4096
    assert cfg_g4_v2.microbatch_size == 4096
    assert cfg_g4_v2.pool_sampling == "linear"

    ckpt_dir = tmp_path / "transformer_v2_ckpts"
    cfg = build_config(
        preset="smoke_transformer",
        overrides={
            "d_model": 32,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "stem_channels": 16,
            "stem_blocks": 1,
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "tile_skip": True,
            "tile_cross_attn": True,
            "ent_schedule": "linear",
            "num_envs": 4,
            "num_steps": 8,
            "seq_chunk_len": 4,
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

    actor_ckpt = ckpt_dir / "actor_latest.msgpack"
    assert actor_ckpt.exists()
    _, act_fn, meta = load_actor_inference_fn(actor_ckpt, env_id="red_4p")
    assert meta["arch"] == "seq_transformer"
    assert meta["tile_skip"] is True
    assert meta["tile_cross_attn"] is True
    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    state = env.init(jax.random.PRNGKey(0))
    action = int(act_fn(state, jax.random.PRNGKey(1)))
    assert bool(state.legal_action_mask[action])
