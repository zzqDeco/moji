"""CLI training entrypoint (`moji-train`) for pure-RL Riichi Mahjong self-play."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any, Sequence

import jax
import jax.numpy as jnp
import mahjax
import optax
from flax import serialization
from flax.training.train_state import TrainState

from moji.checkpoint import (
    list_actor_snapshots,
    load_optimizer_state,
    load_params_for_resume,
    save_checkpoint,
    save_optimizer_state,
)
from moji.config import TrainConfig, load_config_from_cli, resolve_dtype, validate_for_devices
from moji.evaluate import evaluate_policy_inline
from moji.network import build_models
from moji.ppo import make_train_step
from moji.seq_ppo import make_seq_train_step


def _replicate(tree: Any, num_devices: int) -> Any:
    return jax.tree.map(lambda x: jnp.stack([x] * num_devices), tree)


def _unreplicate(tree: Any) -> Any:
    return jax.device_get(jax.tree.map(lambda x: x[0], tree))


def train(cfg: TrainConfig) -> None:
    num_devices = jax.local_device_count()
    validate_for_devices(cfg, num_devices)
    act_dtype = resolve_dtype(cfg.dtype)
    if act_dtype == jnp.bfloat16:
        jax.config.update("jax_default_matmul_precision", "bfloat16")
    envs_per_device = cfg.num_envs // num_devices

    print(
        f"moji-train | backend={jax.default_backend()} devices={num_devices} dtype={act_dtype} "
        f"arch={cfg.arch} critic={cfg.critic_mode} env={cfg.env} round_mode={cfg.round_mode} objective={cfg.objective}",
        flush=True,
    )
    print(cfg.model_dump_json(indent=2), flush=True)

    env_order_points = [0, 0, 0, 0] if cfg.objective == "placement_only" else cfg.order_points
    env = mahjax.make(cfg.env, round_mode=cfg.round_mode, order_points=env_order_points)
    models = build_models(cfg, env.num_actions, dtype=act_dtype)
    # Float32 inference wrapper used for inline evaluation.
    eval_models = build_models(cfg, env.num_actions, dtype=jnp.float32)

    if cfg.arch == "seq_transformer":
        train_step, num_minibatches, switch_step = make_seq_train_step(env, models, cfg, num_devices)
    else:
        train_step, num_minibatches, switch_step = make_train_step(env, models, cfg, num_devices)

    key, net_key, env_key = jax.random.split(jax.random.PRNGKey(cfg.seed), 3)
    params = models.init_params(net_key)
    start_update = 0
    resume_mode = "fresh"
    if cfg.resume_from:
        params, start_update, resume_mode = load_params_for_resume(cfg.resume_from, params, cfg.critic_mode)
        print(f"Loaded {cfg.resume_from} ({resume_mode}, start_update={start_update})", flush=True)

    if cfg.num_updates <= 0:
        print(f"num_updates={cfg.num_updates} <= 0; skipping training loop.", flush=True)
        return

    def lr_schedule(step: jax.Array) -> jax.Array:
        return jnp.where(step < switch_step, cfg.lr, cfg.lr_final)
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adamw(lr_schedule, eps=1e-5),
    )
    train_state = TrainState.create(apply_fn=models.apply_both, params=params, tx=optimizer)
    if cfg.resume_from and resume_mode == "full_resume" and start_update > 0:
        resumed_opt_step = start_update * num_minibatches * cfg.ppo_epochs
        restored_opt = load_optimizer_state(cfg.resume_from, train_state.opt_state, start_update)
        train_state = train_state.replace(
            step=jnp.int32(resumed_opt_step),
            opt_state=restored_opt if restored_opt is not None else train_state.opt_state,
        )
        print(
            f"Aligned train_state.step={resumed_opt_step} "
            f"(opt_state={'restored' if restored_opt is not None else 'fresh'})",
            flush=True,
        )
    train_state = _replicate(train_state, num_devices)

    env_state = jax.pmap(jax.vmap(env.init))(jax.random.split(env_key, (num_devices, envs_per_device)))

    # Opponent pool keeps un-replicated actor weights on host RAM to avoid VRAM growth.
    py_rng = random.Random(cfg.seed)
    opponent_pool: list[Any] = []
    initial_actor_host = jax.device_get(models.extract_actor_params(params))
    if cfg.pool_fraction > 0.0 and cfg.resume_from and resume_mode == "full_resume" and start_update > 0:
        snap_by_step: dict[int, Path] = {}
        for snap_dir in (Path(cfg.resume_from).parent, Path(cfg.checkpoint_dir)):
            for step_num, snap_path in list_actor_snapshots(snap_dir, max_step=start_update):
                snap_by_step[step_num] = snap_path
        for _, snap_path in sorted(snap_by_step.items())[-cfg.pool_size :]:
            try:
                loaded_actor = serialization.from_bytes(initial_actor_host, snap_path.read_bytes())
                opponent_pool.append(jax.device_get(loaded_actor))
            except Exception:
                continue
        if opponent_pool:
            print(
                f"Restored {len(opponent_pool)}/{cfg.pool_size} historical opponent pool snapshots",
                flush=True,
            )
    opp_actor_replicated = _replicate(initial_actor_host, num_devices)

    steps_per_update = cfg.num_envs * cfg.num_steps
    total_updates = start_update + cfg.num_updates
    t_start = time.time()
    last_log_time = t_start
    last_log_update = start_update

    for update_idx in range(start_update + 1, total_updates + 1):
        key, step_key = jax.random.split(key)

        if cfg.pool_fraction > 0.0 and len(opponent_pool) > 0:
            sampled_actor = opponent_pool[py_rng.randrange(len(opponent_pool))]
            opp_actor_replicated = _replicate(sampled_actor, num_devices)
            use_opp = jnp.ones((num_devices,), dtype=jnp.bool_)
        else:
            use_opp = jnp.zeros((num_devices,), dtype=jnp.bool_)

        train_state, env_state, metrics = train_step(
            train_state,
            env_state,
            opp_actor_replicated,
            use_opp,
            jax.random.split(step_key, num_devices),
        )

        rel_update = update_idx - start_update
        should_snapshot = cfg.pool_fraction > 0.0 and (rel_update % cfg.pool_snapshot_interval == 0)
        should_save = (rel_update % cfg.save_interval == 0) or (update_idx == total_updates)
        should_eval = cfg.eval_interval > 0 and ((rel_update % cfg.eval_interval == 0) or (update_idx == total_updates))

        if should_snapshot or should_save or should_eval:
            host_params = _unreplicate(train_state.params)
            host_actor = models.extract_actor_params(host_params)
        else:
            host_params = None
            host_actor = None

        if should_snapshot and host_actor is not None:
            opponent_pool.append(host_actor)
            if len(opponent_pool) > cfg.pool_size:
                opponent_pool.pop(0)

        if rel_update == 1:
            # Synchronize once to separate XLA compile + step 1 from steady-state speed.
            _ = float(metrics["policy_loss"][0])
            now = time.time()
            metric_str = "  ".join(f"{name}={float(val[0]):.4f}" for name, val in metrics.items())
            print(
                f"update {update_idx}/{total_updates} (compile+step1={now - t_start:.1f}s)  "
                f"pool={len(opponent_pool)}/{cfg.pool_size}  {metric_str}",
                flush=True,
            )
            last_log_time = now
            last_log_update = update_idx
        elif (rel_update % cfg.log_interval == 0) or (update_idx == total_updates):
            _ = float(metrics["policy_loss"][0])
            now = time.time()
            dt = max(now - last_log_time, 1e-6)
            delta_u = max(update_idx - last_log_update, 1)
            sps = delta_u * steps_per_update / dt
            sec_per_upd = dt / delta_u
            elapsed_h = (now - t_start) / 3600.0
            metric_str = "  ".join(f"{name}={float(val[0]):.4f}" for name, val in metrics.items())
            print(
                f"update {update_idx}/{total_updates}  {elapsed_h:.3f}h  {sps:,.0f} steps/s  "
                f"sec/upd={sec_per_upd:.2f}s  pool={len(opponent_pool)}/{cfg.pool_size}  {metric_str}",
                flush=True,
            )
            last_log_time = now
            last_log_update = update_idx

        if should_eval and host_actor is not None:
            def _eval_policy(obs_batch: dict[str, Any], _actor=host_actor) -> jax.Array:
                actor_in = eval_models.extract_actor_input(obs_batch, jnp.float32)
                return eval_models.apply_actor(_actor, actor_in)

            eval_res = evaluate_policy_inline(env, _eval_policy, num_seeds=cfg.eval_seeds, seed=cfg.seed)
            print(eval_res.format_summary(label=f"eval@{update_idx} vs rule_based"), flush=True)

        if should_save and host_params is not None and host_actor is not None:
            full_path, actor_path = save_checkpoint(cfg.checkpoint_dir, update_idx, host_params, host_actor, cfg)
            save_optimizer_state(cfg.checkpoint_dir, update_idx, _unreplicate(train_state.opt_state))
            print(f"Saved checkpoint: {full_path} (actor: {actor_path})", flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    cfg = load_config_from_cli(argv)
    train(cfg)


if __name__ == "__main__":
    main()
