"""Route 1 Sequence-Level PPO: Incremental KV-Cached Rollout + 2D-Masked Causal Chunk Prefill SGD."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

# Import Mahjax at module level so its caches never capture JAX tracers.
import mahjax  # noqa: F401
from flax.training.train_state import TrainState

from moji.config import TrainConfig, resolve_dtype
from moji.features import (
    extract_compact_public_features,
    extract_oracle_extra,
    extract_round_header,
)
from moji.network import ModelBundle
from moji.ppo import (
    Transition,
    build_learner_seat_mask,
    gae,
    hl_gauss_value_loss,
    log_policy,
    make_stepping_fn,
    select_action_value,
)
from moji.transformer import MAX_CACHE_EVENTS, SeqTransformerHandles, build_packed_round_sequence


def make_seq_train_step(
    env: Any,
    models: ModelBundle,
    cfg: TrainConfig,
    num_devices: int,
):
    """Build a `jax.pmap`-compiled PPO train step for Route 1 (`arch='seq_transformer'`).

    - Rollout initializes per-table public KV caches once at `t=0` and performs O(1) incremental
      public event append + O(1) private query steps across `cfg.num_steps`.
    - PPO SGD packs `cfg.seq_chunk_len`-step trajectory chunks into static-shape
      `[PublicEvents, DecisionQueries]` sequences with exact 2D causal public/private attention masks.
    """
    seq_handles: SeqTransformerHandles = models.seq_handles
    assert seq_handles is not None, "make_seq_train_step requires a seq_transformer ModelBundle"

    envs_per_device = cfg.num_envs // num_devices
    mb_per_device = cfg.minibatch_size // num_devices
    num_minibatches = (envs_per_device * cfg.num_steps) // mb_per_device
    micro_size = min(cfg.microbatch_size, mb_per_device) if cfg.microbatch_size is not None else mb_per_device
    num_micro = mb_per_device // micro_size
    prefill_chunk = envs_per_device if envs_per_device <= 8192 else min(micro_size, envs_per_device)
    num_prefill_chunks = envs_per_device // prefill_chunk
    encode_chunk = envs_per_device if envs_per_device <= 8192 else micro_size
    num_encode_chunks = envs_per_device // encode_chunk

    chunk_len = cfg.seq_chunk_len
    num_t_chunks = cfg.num_steps // chunk_len
    chunks_per_mb = mb_per_device // chunk_len
    chunks_per_micro = micro_size // chunk_len
    num_chunks_total = num_t_chunks * envs_per_device

    feat_dtype = resolve_dtype(cfg.dtype)
    head_dim = cfg.d_model // cfg.num_heads
    bins = jnp.linspace(cfg.value_min, cfg.value_max, cfg.num_bins)
    step_fn = make_stepping_fn(env, cfg)
    seat_mask, pure_envs = build_learner_seat_mask(envs_per_device, cfg.pool_fraction)
    num_pool_envs = envs_per_device - pure_envs
    has_pool_slice = num_pool_envs > 0

    uses_privileged = cfg.critic_mode == "fused_oracle"
    switch_step = cfg.switch_at * num_minibatches * cfg.ppo_epochs

    def observe_fn(state: Any) -> dict[str, jax.Array]:
        return env.observe_privileged(state) if uses_privileged else env.observe(state)

    def _extract_step_features(
        obs_batch: dict[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        tiles = jax.vmap(lambda o: extract_compact_public_features(o, dtype=feat_dtype))(obs_batch)
        round_hdr = jax.vmap(extract_round_header)(obs_batch)
        seat_wind = obs_batch["seat_wind"].astype(jnp.int32)
        if uses_privileged:
            oracle_extra = jax.vmap(lambda o: extract_oracle_extra(o, dtype=feat_dtype))(obs_batch)
        else:
            oracle_extra = jnp.zeros((tiles.shape[0], 1), dtype=feat_dtype)
        return tiles, round_hdr, seat_wind, oracle_extra

    def _gather_candidate_event(
        action_history: jax.Array,
        seat_wind: jax.Array,
        round_step: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Gather the candidate single new public event at `pos = max(round_step - 1, 0)`."""
        pos = jnp.maximum(round_step - 1, jnp.int32(0))
        b_idx = jnp.arange(action_history.shape[0], dtype=jnp.int32)
        rel_p = action_history[b_idx, 0, pos].astype(jnp.int32)
        ev_wind = jnp.mod(rel_p + seat_wind.astype(jnp.int32), 4)
        ev_act = action_history[b_idx, 1, pos].astype(jnp.int32)
        ev_tsumo = action_history[b_idx, 2, pos].astype(jnp.int32)
        return ev_act, ev_wind, ev_tsumo

    def ent_coef_at(step: jax.Array) -> jax.Array:
        if cfg.ent_schedule == "linear":
            frac = jnp.clip(step.astype(jnp.float32) / jnp.maximum(jnp.float32(switch_step), 1.0), 0.0, 1.0)
            return jnp.float32(cfg.ent_coef) + frac * jnp.float32(cfg.ent_coef_final - cfg.ent_coef)
        return jnp.where(step < switch_step, jnp.float32(cfg.ent_coef), jnp.float32(cfg.ent_coef_final))

    def rollout(
        params: Any,
        env_state: Any,
        opp_actor_params: Any,
        use_opp: jax.Array,
        key: jax.Array,
    ) -> tuple[Any, Transition]:
        def _prefill_learner_chunk(state_c: Any) -> tuple[Any, jax.Array]:
            obs_c = jax.vmap(env.observe)(state_c)
            hdr_c = jax.vmap(extract_round_header)(obs_c)
            wind_c = obs_c["seat_wind"].astype(jnp.int32)
            return seq_handles.prefill_cache(params, obs_c["action_history"], hdr_c, wind_c)

        if num_prefill_chunks > 1:
            state_chunks = jax.tree.map(
                lambda x: x.reshape(num_prefill_chunks, prefill_chunk, *x.shape[1:]),
                env_state,
            )
            kv_chunks, clen_chunks = jax.lax.map(_prefill_learner_chunk, state_chunks)
            init_kv_cache = jax.tree.map(lambda x: x.reshape(envs_per_device, *x.shape[2:]), kv_chunks)
            init_cache_len = clen_chunks.reshape(envs_per_device)
        else:
            init_kv_cache, init_cache_len = _prefill_learner_chunk(env_state)

        if has_pool_slice:
            def _prefill_opp(_: Any) -> tuple[Any, jax.Array]:
                pool_st = jax.tree.map(lambda x: x[pure_envs:], env_state)
                obs_p = jax.vmap(env.observe)(pool_st)
                hdr_p = jax.vmap(extract_round_header)(obs_p)
                wind_p = obs_p["seat_wind"].astype(jnp.int32)
                return seq_handles.prefill_actor_cache(opp_actor_params, obs_p["action_history"], hdr_p, wind_p)

            def _zero_opp(_: Any) -> tuple[Any, jax.Array]:
                z_kv = jnp.zeros((num_pool_envs, cfg.num_kv_heads, MAX_CACHE_EVENTS, head_dim), dtype=feat_dtype)
                return tuple((z_kv, z_kv) for _ in range(cfg.num_layers)), jnp.zeros((num_pool_envs,), dtype=jnp.int32)

            init_opp_kv, init_opp_clen = jax.lax.cond(use_opp, _prefill_opp, _zero_opp, operand=None)
        else:
            init_opp_kv = ()
            init_opp_clen = jnp.zeros((0,), dtype=jnp.int32)

        init_round = env_state.round_state.round.astype(jnp.int32)
        init_honba = env_state.round_state.honba.astype(jnp.int32)
        init_prev_done = jnp.zeros((envs_per_device,), dtype=jnp.bool_)

        def _encode_obs_chunk(state_c: Any):
            obs_c = jax.vmap(observe_fn)(state_c)
            tiles_c, hdr_c, wind_c, oracle_c = _extract_step_features(obs_c)
            q_tok_c, h_oracle_c = seq_handles.encode_decision_inputs(params, tiles_c, oracle_c)
            return obs_c, q_tok_c, h_oracle_c, hdr_c, wind_c

        def scan_step(carry: tuple[Any, ...], step_key: jax.Array):
            state, kv_cache, cache_len, opp_kv, opp_clen, prev_round, prev_honba, prev_done = carry
            action_key, opp_key, env_key = jax.random.split(step_key, 3)

            cur_round = state.round_state.round.astype(jnp.int32)
            cur_honba = state.round_state.honba.astype(jnp.int32)
            is_new_round = prev_done | (cur_round != prev_round) | (cur_honba != prev_honba)

            # Run the lightweight 34-tile forward stem & Oracle encoder full-batch (up to 8192 envs)
            # without lax.map or PyTree reshapes, keeping outer-scan `kv_cache` 100% in-place.
            if num_encode_chunks > 1:
                state_chunks = jax.tree.map(
                    lambda x: x.reshape(num_encode_chunks, encode_chunk, *x.shape[1:]),
                    state,
                )
                obs_chunks, q_tok_chunks, h_ora_chunks, hdr_chunks, wind_chunks = jax.lax.map(
                    _encode_obs_chunk, state_chunks
                )
                obs = jax.tree.map(lambda x: x.reshape(envs_per_device, *x.shape[2:]), obs_chunks)
                q_tok = jax.tree.map(lambda x: x.reshape(envs_per_device, *x.shape[2:]), q_tok_chunks)
                h_oracle = h_ora_chunks.reshape(envs_per_device, -1)
                round_hdr = hdr_chunks.reshape(envs_per_device, 6)
                seat_wind = wind_chunks.reshape(envs_per_device)
            else:
                obs, q_tok, h_oracle, round_hdr, seat_wind = _encode_obs_chunk(state)

            clen_reset = jnp.where(is_new_round, jnp.int32(0), cache_len)
            rstep = (obs["action_history"][:, 1, :] >= 0).sum(axis=-1).astype(jnp.int32)
            has_new = rstep > clen_reset
            ev_act, ev_wind, ev_tsumo = _gather_candidate_event(obs["action_history"], seat_wind, rstep)
            logits, value_logits, kv_cache, cache_len = seq_handles.step_cache_with_encoded(
                params,
                kv_cache,
                clen_reset,
                has_new,
                ev_act,
                ev_wind,
                ev_tsumo,
                round_hdr,
                q_tok,
                seat_wind,
                h_oracle,
            )

            log_probs = log_policy(logits, state.legal_action_mask)
            action = jax.random.categorical(action_key, log_probs)
            value = (jax.nn.softmax(value_logits) * bins).sum(axis=1)

            if has_pool_slice:
                seat_is_learner = seat_mask[jnp.arange(envs_per_device), state.current_player]
                is_learner = jnp.where(use_opp, seat_is_learner, jnp.bool_(True))

                def _run_opp(_: Any) -> tuple[jax.Array, Any, jax.Array]:
                    obs_pool = jax.tree.map(lambda x: x[pure_envs:], obs)
                    tiles_p = jax.vmap(lambda o: extract_compact_public_features(o, dtype=feat_dtype))(obs_pool)
                    q_tok_p = seq_handles.encode_actor_query(opp_actor_params, tiles_p)
                    clen_p = jnp.where(is_new_round[pure_envs:], jnp.int32(0), opp_clen)
                    rstep_p = rstep[pure_envs:]
                    has_new_p = rstep_p > clen_p
                    opp_logits, next_opp_kv, next_opp_clen = seq_handles.step_actor_cache_with_encoded(
                        opp_actor_params,
                        opp_kv,
                        clen_p,
                        has_new_p,
                        ev_act[pure_envs:],
                        ev_wind[pure_envs:],
                        ev_tsumo[pure_envs:],
                        round_hdr[pure_envs:],
                        q_tok_p,
                        seat_wind[pure_envs:],
                    )
                    opp_log_probs = log_policy(opp_logits, state.legal_action_mask[pure_envs:])
                    opp_act = jax.random.categorical(opp_key, opp_log_probs)
                    pool_act = jnp.where(is_learner[pure_envs:], action[pure_envs:], opp_act)
                    return pool_act, next_opp_kv, next_opp_clen

                def _skip_opp(_: Any) -> tuple[jax.Array, Any, jax.Array]:
                    return action[pure_envs:], opp_kv, opp_clen

                pool_action, opp_kv, opp_clen = jax.lax.cond(use_opp, _run_opp, _skip_opp, operand=None)
                action = action.at[pure_envs:].set(pool_action)
            else:
                is_learner = jnp.ones((envs_per_device,), dtype=jnp.bool_)

            next_state, reward, done = jax.vmap(step_fn)(
                state,
                action,
                jax.random.split(env_key, envs_per_device),
            )
            tr = Transition(
                obs=obs,
                legal=state.legal_action_mask,
                player=state.current_player,
                action=action,
                log_prob=select_action_value(log_probs, action),
                value=value,
                reward=reward,
                done=done,
                is_learner=is_learner,
            )
            next_carry = (next_state, kv_cache, cache_len, opp_kv, opp_clen, cur_round, cur_honba, done)
            return next_carry, tr

        init_carry = (
            env_state,
            init_kv_cache,
            init_cache_len,
            init_opp_kv,
            init_opp_clen,
            init_round,
            init_honba,
            init_prev_done,
        )
        final_carry, transitions = jax.lax.scan(scan_step, init_carry, jax.random.split(key, cfg.num_steps))
        return final_carry[0], transitions

    def seq_loss_fn(
        params: Any,
        microbatch: tuple[Transition, jax.Array, jax.Array, jax.Array, jax.Array],
        ent_coef: jax.Array,
        drop_key: jax.Array,
    ):
        t_c, adv_c, target_c, mask_c, new_rnd_c = microbatch
        # Leading dims: (B_chunks, C, ...)
        bsz_c = adv_c.shape[0]
        obs_flat = jax.tree.map(lambda x: x.reshape(bsz_c * chunk_len, *x.shape[2:]), t_c.obs)
        tiles_flat = jax.vmap(lambda o: extract_compact_public_features(o, dtype=feat_dtype))(obs_flat)
        hdr_flat = jax.vmap(extract_round_header)(obs_flat)
        if uses_privileged:
            oracle_flat = jax.vmap(lambda o: extract_oracle_extra(o, dtype=feat_dtype))(obs_flat)
        else:
            oracle_flat = jnp.zeros((bsz_c * chunk_len, 1), dtype=feat_dtype)

        tiles_c = tiles_flat.reshape(bsz_c, chunk_len, *tiles_flat.shape[1:])
        hdr_c = hdr_flat.reshape(bsz_c, chunk_len, 6)
        oracle_c = oracle_flat.reshape(bsz_c, chunk_len, *oracle_flat.shape[1:])
        wind_c = t_c.obs["seat_wind"].astype(jnp.int32)

        packed = jax.vmap(build_packed_round_sequence)(
            t_c.obs["action_history"],
            hdr_c,
            wind_c,
            new_rnd_c,
        )
        logits_c, value_logits_c = seq_handles.forward_packed_chunk(
            params, tiles_c, packed, oracle_c, drop_key, False
        )

        logits = logits_c.reshape(bsz_c * chunk_len, -1)
        value_logits = value_logits_c.reshape(bsz_c * chunk_len, -1)
        legal = t_c.legal.reshape(bsz_c * chunk_len, -1)
        action = t_c.action.reshape(bsz_c * chunk_len)
        old_log_prob = t_c.log_prob.reshape(bsz_c * chunk_len)
        advantage = adv_c.reshape(bsz_c * chunk_len)
        target = target_c.reshape(bsz_c * chunk_len)
        train_mask = mask_c.reshape(bsz_c * chunk_len)

        log_probs = log_policy(logits, legal)
        log_ratio = select_action_value(log_probs, action) - old_log_prob
        ratio = jnp.exp(log_ratio)
        clipped_ratio = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)

        weight = train_mask.astype(jnp.float32)
        denom = jnp.maximum(weight.sum(), 1.0)

        def wmean(x: jax.Array) -> jax.Array:
            return (x * weight).sum() / denom

        metrics = {
            "policy_loss": wmean(-jnp.minimum(ratio * advantage, clipped_ratio * advantage)),
            "value_loss": wmean(hl_gauss_value_loss(value_logits, target, bins)),
            "entropy": wmean(-(jnp.exp(log_probs) * log_probs).sum(axis=1)),
            "kl": wmean(ratio - 1.0 - log_ratio),
        }
        loss = metrics["policy_loss"] - ent_coef * metrics["entropy"] + cfg.value_coef * metrics["value_loss"]
        return loss, metrics

    def update(train_state: TrainState, t: Transition, key: jax.Array):
        advantage, known = jax.vmap(gae, in_axes=(1, None), out_axes=1)(t, cfg.gae_lambda)
        value_adv, _ = jax.vmap(gae, in_axes=(1, None), out_axes=1)(t, cfg.value_lambda)
        target = t.value + value_adv
        train_mask = known & t.is_learner

        weight = train_mask.astype(jnp.float32)
        total_weight = jnp.maximum(jax.lax.psum(weight.sum(), "device"), 1.0)

        def global_mean(x: jax.Array) -> jax.Array:
            return jax.lax.psum((x * weight).sum(), "device") / total_weight

        target_mean = global_mean(target)
        target_var = global_mean((target - target_mean) ** 2)
        explained_variance = 1.0 - global_mean((target - t.value) ** 2) / jnp.maximum(target_var, 1e-8)

        adv_mean = global_mean(advantage)
        adv_centered = advantage - adv_mean
        adv_std = jnp.sqrt(global_mean(adv_centered**2)) + 1e-8
        advantage = adv_centered / adv_std

        # Exact round boundary detection across (T, envs_per_device).
        r_num = t.obs["round"].astype(jnp.int32)
        h_num = t.obs["honba"].astype(jnp.int32)
        if cfg.num_steps > 1:
            step_new_round = t.done[:-1] | (r_num[1:] != r_num[:-1]) | (h_num[1:] != h_num[:-1])
            global_new_round = jnp.concatenate(
                [jnp.zeros((1, envs_per_device), dtype=jnp.bool_), step_new_round],
                axis=0,
            )
        else:
            global_new_round = jnp.zeros((1, envs_per_device), dtype=jnp.bool_)

        def _to_chunks(x: jax.Array) -> jax.Array:
            # (T, E_dev, ...) -> (num_t_chunks, C, E_dev, ...) -> (num_t_chunks * E_dev, C, ...)
            reshaped = x.reshape(num_t_chunks, chunk_len, envs_per_device, *x.shape[2:])
            transposed = jnp.swapaxes(reshaped, 1, 2)
            return transposed.reshape(num_chunks_total, chunk_len, *x.shape[2:])

        chunk_new_round = _to_chunks(global_new_round).at[:, 0].set(False)
        data = (
            jax.tree.map(_to_chunks, t),
            _to_chunks(advantage),
            _to_chunks(target),
            _to_chunks(train_mask),
            chunk_new_round,
        )
        grad_and_val = jax.grad(seq_loss_fn, has_aux=True)

        def sgd_step(ts: TrainState, step_inputs: tuple[jax.Array, jax.Array]):
            chunk_rows, sgd_key = step_inputs
            ent_coef = ent_coef_at(ts.step)
            if num_micro == 1:
                minibatch = jax.tree.map(lambda x: x[chunk_rows], data)
                grads, metrics = grad_and_val(ts.params, minibatch, ent_coef, sgd_key)
            else:
                micro_rows = chunk_rows.reshape(num_micro, chunks_per_micro)
                micro_keys = jax.random.split(sgd_key, num_micro)
                init_grads = jax.tree.map(jnp.zeros_like, ts.params)
                init_metrics = {
                    "policy_loss": jnp.float32(0.0),
                    "value_loss": jnp.float32(0.0),
                    "entropy": jnp.float32(0.0),
                    "kl": jnp.float32(0.0),
                }

                def accum_step(carry, item):
                    g_acc, m_acc = carry
                    m_rows, m_key = item
                    microbatch = jax.tree.map(lambda x: x[m_rows], data)
                    g, m = grad_and_val(ts.params, microbatch, ent_coef, m_key)
                    g_acc = jax.tree.map(lambda a, b: a + b, g_acc, g)
                    m_acc = jax.tree.map(lambda a, b: a + b, m_acc, m)
                    return (g_acc, m_acc), None

                (g_sum, m_sum), _ = jax.lax.scan(accum_step, (init_grads, init_metrics), (micro_rows, micro_keys))
                inv = jnp.float32(1.0 / num_micro)
                grads = jax.tree.map(lambda x: x * inv, g_sum)
                metrics = jax.tree.map(lambda x: x * inv, m_sum)

            grads = jax.lax.pmean(grads, "device")
            return ts.apply_gradients(grads=grads), metrics

        def epoch_step(ts: TrainState, epoch_key: jax.Array):
            perm_key, drop_key = jax.random.split(epoch_key)
            chunk_rows = jax.random.permutation(perm_key, num_chunks_total).reshape(num_minibatches, chunks_per_mb)
            sgd_keys = jax.random.split(drop_key, num_minibatches)
            return jax.lax.scan(sgd_step, ts, (chunk_rows, sgd_keys))

        train_state, epoch_metrics = jax.lax.scan(epoch_step, train_state, jax.random.split(key, cfg.ppo_epochs))
        metrics = jax.lax.pmean(jax.tree.map(jnp.mean, epoch_metrics), "device")
        num_samples = cfg.num_steps * envs_per_device
        metrics = {
            **metrics,
            "explained_variance": explained_variance,
            "learner_frac": global_mean(jnp.ones_like(weight)) * (total_weight / (num_devices * num_samples)),
        }
        return train_state, metrics

    @partial(jax.pmap, axis_name="device")
    def train_step(
        train_state: TrainState,
        env_state: Any,
        opp_actor_params: Any,
        use_opp: jax.Array,
        key: jax.Array,
    ):
        rollout_key, update_key = jax.random.split(key)
        env_state, t = rollout(train_state.params, env_state, opp_actor_params, use_opp, rollout_key)
        train_state, metrics = update(train_state, t, update_key)
        return train_state, env_state, metrics

    return train_step, num_minibatches, switch_step
