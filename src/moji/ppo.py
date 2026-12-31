"""Core PPO machinery: terminal-aware auto-reset, L2-resident chunked rollout/SGD, opponent pool, GAE, HL-Gauss."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from moji.config import TrainConfig, resolve_dtype
from moji.features import (
    append_oracle_channels,
    extract_oracle_extra,
    extract_public_features,
)
from moji.network import ModelBundle


class Transition(NamedTuple):
    obs: dict[str, jax.Array]
    legal: jax.Array
    player: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    is_learner: jax.Array


def compute_places(scores: jax.Array, init_wind: jax.Array) -> jax.Array:
    """Return 0-indexed placements (0=1st .. 3=4th) for all 4 players."""
    order = jnp.lexsort((init_wind, -scores))
    return jnp.zeros(4, dtype=jnp.int32).at[order].set(jnp.arange(4, dtype=jnp.int32))


def make_stepping_fn(env: Any, cfg: TrainConfig) -> Callable[[Any, jax.Array, jax.Array], tuple[Any, jax.Array, jax.Array]]:
    """Wrap `env.step` with auto-reset while extracting pre-reset terminal rewards."""
    placement_table = jnp.asarray(cfg.placement_rewards, dtype=jnp.float32)
    reward_scale = jnp.float32(cfg.reward_scale)
    use_placement_only = cfg.objective == "placement_only"
    false = jnp.bool_(False)

    def wrapped_step(state: Any, action: jax.Array, key: jax.Array) -> tuple[Any, jax.Array, jax.Array]:
        key1, key2 = jax.random.split(key)
        state = jax.lax.cond(
            state.terminated | state.truncated,
            lambda: state.replace(
                terminated=false,
                truncated=false,
                rewards=jnp.zeros_like(state.rewards),
            ),
            lambda: state,
        )
        stepped = env.step(state, action, key1)
        done = stepped.terminated | stepped.truncated

        if use_placement_only:
            places = compute_places(stepped.round_state.score, stepped.round_state.init_wind)
            step_reward = jnp.where(
                stepped.terminated,
                placement_table[places],
                jnp.zeros(4, dtype=jnp.float32),
            )
        else:
            step_reward = stepped.rewards / reward_scale

        init_state = env.init(key2)
        next_state = jax.lax.cond(
            done,
            lambda: init_state.replace(
                terminated=stepped.terminated,
                truncated=stepped.truncated,
                rewards=stepped.rewards,
            ),
            lambda: stepped,
        )
        return next_state, step_reward.astype(jnp.float32), done

    return wrapped_step


def build_learner_seat_mask(envs_per_device: int, pool_fraction: float) -> tuple[jax.Array, int]:
    """Build per-env (envs_per_device, 4) bool seat mask with balanced 2v2 opponent pairings."""
    num_pool_envs = int(round(envs_per_device * pool_fraction))
    num_pool_envs = max(0, min(envs_per_device, num_pool_envs))
    pure_envs = envs_per_device - num_pool_envs

    patterns = jnp.array(
        [
            [True, True, False, False],
            [True, False, True, False],
            [True, False, False, True],
            [False, True, True, False],
            [False, True, False, True],
            [False, False, True, True],
        ],
        dtype=jnp.bool_,
    )
    mask = jnp.ones((envs_per_device, 4), dtype=jnp.bool_)
    if num_pool_envs > 0:
        pool_idx = jnp.arange(num_pool_envs) % len(patterns)
        mask = mask.at[pure_envs:].set(patterns[pool_idx])
    return mask, pure_envs


def log_policy(logits: jax.Array, legal: jax.Array) -> jax.Array:
    return jax.nn.log_softmax(jnp.where(legal, logits, -1e9))


def select_action_value(x: jax.Array, action: jax.Array) -> jax.Array:
    return jnp.take_along_axis(x, action[:, None], axis=1)[:, 0]


def gae(t: Transition, gae_lambda: float) -> tuple[jax.Array, jax.Array]:
    """Per-seat reverse undiscounted GAE across a rollout of one game sequence.

    Returns `(advantages, known)` where `known` is False for a player's trailing
    action(s) whose game did not terminate before the end of the rollout.
    """

    def step(carry: tuple[jax.Array, ...], tr: Transition):
        advantage, next_value, rewards, known = carry
        advantage = jnp.where(tr.done, 0.0, advantage)
        next_value = jnp.where(tr.done, 0.0, next_value)
        rewards = jnp.where(tr.done, 0.0, rewards)
        known = known | tr.done
        rewards = rewards + tr.reward
        delta = rewards[tr.player] + next_value[tr.player] - tr.value
        new_adv = jnp.where(known[tr.player], delta + gae_lambda * advantage[tr.player], 0.0)
        new_carry = (
            advantage.at[tr.player].set(new_adv),
            next_value.at[tr.player].set(tr.value),
            rewards.at[tr.player].set(0.0),
            known.at[tr.player].set(True),
        )
        return new_carry, (new_adv, known[tr.player])

    init = (jnp.zeros(4), jnp.zeros(4), jnp.zeros(4), jnp.zeros(4, dtype=jnp.bool_))
    return jax.lax.scan(step, init, t, reverse=True)[1]


def hl_gauss_value_loss(value_logits: jax.Array, target: jax.Array, bins: jax.Array) -> jax.Array:
    """Categorical cross-entropy to a truncated Gaussian target (HL-Gauss)."""
    width = bins[1] - bins[0]
    edges = jnp.append(bins - width / 2.0, bins[-1] + width / 2.0)
    clipped = jnp.clip(target, bins[0], bins[-1])
    probs = jnp.diff(jax.scipy.stats.norm.cdf(edges, clipped[:, None], 0.75 * width))
    probs = probs / jnp.maximum(probs.sum(axis=1, keepdims=True), 1e-8)
    return -(probs * jax.nn.log_softmax(value_logits)).sum(axis=1)


def make_train_step(
    env: Any,
    models: ModelBundle,
    cfg: TrainConfig,
    num_devices: int,
):
    """Build a `jax.pmap`-compiled PPO train step supporting fused_oracle, legacy oracle, and shared."""
    envs_per_device = cfg.num_envs // num_devices
    mb_per_device = cfg.minibatch_size // num_devices
    num_minibatches = (envs_per_device * cfg.num_steps) // mb_per_device
    micro_size = min(cfg.microbatch_size, mb_per_device) if cfg.microbatch_size is not None else mb_per_device
    num_micro = mb_per_device // micro_size
    rollout_chunk = min(micro_size, envs_per_device)
    num_r_chunks = envs_per_device // rollout_chunk

    feat_dtype = resolve_dtype(cfg.dtype)
    bins = jnp.linspace(cfg.value_min, cfg.value_max, cfg.num_bins)
    step_fn = make_stepping_fn(env, cfg)
    seat_mask, pure_envs = build_learner_seat_mask(envs_per_device, cfg.pool_fraction)
    has_pool_slice = pure_envs < envs_per_device

    is_fused_oracle = cfg.critic_mode == "fused_oracle"
    is_legacy_oracle = cfg.critic_mode == "oracle"
    uses_privileged = is_fused_oracle or is_legacy_oracle
    switch_step = cfg.switch_at * num_minibatches * cfg.ppo_epochs

    def observe_fn(state: Any) -> dict[str, jax.Array]:
        return env.observe_privileged(state) if uses_privileged else env.observe(state)

    def _extract_pair(obs_batch: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        pub_x = jax.vmap(lambda o: extract_public_features(o, dtype=feat_dtype))(obs_batch)
        if is_fused_oracle:
            critic_x = jax.vmap(lambda o: extract_oracle_extra(o, dtype=feat_dtype))(obs_batch)
        elif is_legacy_oracle:
            critic_x = jax.vmap(lambda px, o: append_oracle_channels(px, o, dtype=feat_dtype))(pub_x, obs_batch)
        else:
            critic_x = pub_x
        return pub_x, critic_x

    def ent_coef_at(step: jax.Array) -> jax.Array:
        return jnp.where(step < switch_step, cfg.ent_coef, cfg.ent_coef_final)

    def rollout(
        params: Any,
        env_state: Any,
        opp_actor_params: Any,
        use_opp: jax.Array,
        key: jax.Array,
    ) -> tuple[Any, Transition]:
        def _eval_chunk(state_chunk: Any) -> tuple[dict[str, jax.Array], jax.Array, jax.Array]:
            obs_c = jax.vmap(observe_fn)(state_chunk)
            pub_c, critic_c = _extract_pair(obs_c)
            logits_c, value_logits_c = models.apply_both(params, pub_c, critic_c, None, True)
            return obs_c, logits_c, value_logits_c

        def step(state: Any, step_key: jax.Array):
            action_key, opp_key, env_key = jax.random.split(step_key, 3)

            if num_r_chunks > 1:
                state_chunks = jax.tree.map(
                    lambda x: x.reshape(num_r_chunks, rollout_chunk, *x.shape[1:]),
                    state,
                )
                obs_chunks, logits_chunks, value_chunks = jax.lax.map(_eval_chunk, state_chunks)
                obs = jax.tree.map(lambda x: x.reshape(envs_per_device, *x.shape[2:]), obs_chunks)
                logits = logits_chunks.reshape(envs_per_device, -1)
                value_logits = value_chunks.reshape(envs_per_device, -1)
            else:
                obs, logits, value_logits = _eval_chunk(state)

            log_probs = log_policy(logits, state.legal_action_mask)
            action = jax.random.categorical(action_key, log_probs)
            value = (jax.nn.softmax(value_logits) * bins).sum(axis=1)

            if has_pool_slice:
                seat_is_learner = seat_mask[jnp.arange(envs_per_device), state.current_player]
                is_learner = jnp.where(use_opp, seat_is_learner, jnp.bool_(True))

                def _run_opp(_: Any) -> jax.Array:
                    obs_pool = jax.tree.map(lambda x: x[pure_envs:], obs)
                    pub_pool = jax.vmap(lambda o: extract_public_features(o, dtype=feat_dtype))(obs_pool)
                    opp_logits = models.apply_actor(opp_actor_params, pub_pool)
                    opp_log_probs = log_policy(opp_logits, state.legal_action_mask[pure_envs:])
                    opp_action = jax.random.categorical(opp_key, opp_log_probs)
                    return jnp.where(is_learner[pure_envs:], action[pure_envs:], opp_action)

                def _skip_opp(_: Any) -> jax.Array:
                    return action[pure_envs:]

                pool_action = jax.lax.cond(use_opp, _run_opp, _skip_opp, operand=None)
                action = action.at[pure_envs:].set(pool_action)
            else:
                is_learner = jnp.ones((envs_per_device,), dtype=jnp.bool_)

            next_state, reward, done = jax.vmap(step_fn)(
                state,
                action,
                jax.random.split(env_key, envs_per_device),
            )
            return next_state, Transition(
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

        return jax.lax.scan(step, env_state, jax.random.split(key, cfg.num_steps))

    def loss_fn(
        params: Any,
        microbatch: tuple[Transition, jax.Array, jax.Array, jax.Array],
        ent_coef: jax.Array,
        drop_key: jax.Array,
    ):
        t, advantage, target, train_mask = microbatch
        pub_x, critic_x = _extract_pair(t.obs)
        logits, value_logits = models.apply_both(params, pub_x, critic_x, drop_key, False)

        log_probs = log_policy(logits, t.legal)
        log_ratio = select_action_value(log_probs, t.action) - t.log_prob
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

        data = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), (t, advantage, target, train_mask))
        num_samples = cfg.num_steps * envs_per_device
        grad_and_val = jax.grad(loss_fn, has_aux=True)

        def sgd_step(ts: TrainState, step_inputs: tuple[jax.Array, jax.Array]):
            rows, sgd_key = step_inputs
            ent_coef = ent_coef_at(ts.step)
            if num_micro == 1:
                minibatch = jax.tree.map(lambda x: x[rows], data)
                grads, metrics = grad_and_val(ts.params, minibatch, ent_coef, sgd_key)
            else:
                micro_rows = rows.reshape(num_micro, micro_size)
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
            rows = jax.random.permutation(perm_key, num_samples).reshape(num_minibatches, -1)
            sgd_keys = jax.random.split(drop_key, num_minibatches)
            return jax.lax.scan(sgd_step, ts, (rows, sgd_keys))

        train_state, epoch_metrics = jax.lax.scan(epoch_step, train_state, jax.random.split(key, cfg.ppo_epochs))
        metrics = jax.lax.pmean(jax.tree.map(jnp.mean, epoch_metrics), "device")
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
