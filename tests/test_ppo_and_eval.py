"""Fast smoke tests for PPO training (oracle/shared), checkpoint resume/transfer, and Duplicate Mahjong eval."""

from __future__ import annotations

import json
import random
from pathlib import Path

import jax
import jax.numpy as jnp
import mahjax
import numpy as np
import optax
from flax.training.train_state import TrainState

from moji.checkpoint import (
    list_actor_snapshots,
    load_actor_inference_fn,
    load_optimizer_state,
    load_params_for_resume,
    save_checkpoint,
)
from moji.config import build_config
from moji.evaluate import evaluate_duplicate, export_html_replay, load_agent
from moji.network import build_models
from moji.train import sample_opponent_index, train

FAST_OVERRIDES = {
    "channels": 16,
    "blocks": 1,
    "num_envs": 4,
    "num_steps": 8,
    "minibatch_size": 16,
    "eval_interval": 0,
    "log_interval": 1,
}


def test_smoke_train_oracle_pool_eval_and_html(tmp_path: Path):
    ckpt_dir = tmp_path / "fused_oracle_ckpts"
    cfg = build_config(
        preset="smoke",
        overrides={
            **FAST_OVERRIDES,
            "critic_mode": "fused_oracle",
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "oracle_dropout": 0.25,
            "microbatch_size": 4,
            "num_updates": 2,
            "save_interval": 2,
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
    assert np.isfinite(res.place_mean)
    assert abs(sum(res.place_rates) - 1.0) < 1e-6

    replay_path = tmp_path / "replay.html"
    saved = export_html_replay(env, focal_fn, focal_obs, opp_fn, opp_obs, replay_path, seed=0, max_steps=64)
    assert saved.exists()
    assert saved.stat().st_size > 1000

    _, act_fn, meta = load_actor_inference_fn(actor_ckpt, env_id="red_4p")
    assert meta["critic_mode"] == "fused_oracle"
    state = env.init(jax.random.PRNGKey(0))
    action = int(act_fn(state, jax.random.PRNGKey(1)))
    assert bool(state.legal_action_mask[action])


def test_smoke_train_shared_placement_and_resume_transfer(tmp_path: Path):
    # Verify full_resume and cross-stage actor_transfer directly (fast, no extra pmap compile).
    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    cfg_oracle = build_config(
        preset="smoke",
        overrides={**FAST_OVERRIDES, "critic_mode": "oracle", "checkpoint_dir": str(tmp_path / "ckpt")},
    )
    models = build_models(cfg_oracle, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(0))
    full_path, actor_path = save_checkpoint(
        tmp_path / "ckpt",
        step=7,
        full_params=params,
        actor_params=models.extract_actor_params(params),
        cfg=cfg_oracle,
    )

    fresh_params = models.init_params(jax.random.PRNGKey(1))
    resumed, start_step, mode = load_params_for_resume(full_path, fresh_params, "oracle")
    assert mode == "full_resume"
    assert start_step == 7
    np.testing.assert_allclose(
        np.asarray(resumed["critic"]["params"]["Dense_1"]["kernel"]),
        np.asarray(params["critic"]["params"]["Dense_1"]["kernel"]),
    )

    transferred, t_step, t_mode = load_params_for_resume(actor_path, fresh_params, "oracle")
    assert t_mode == "actor_transfer"
    assert t_step == 0
    np.testing.assert_allclose(
        np.asarray(transferred["actor"]["params"]["Dense_1"]["kernel"]),
        np.asarray(params["actor"]["params"]["Dense_1"]["kernel"]),
    )
    np.testing.assert_allclose(
        np.asarray(transferred["critic"]["params"]["Dense_1"]["kernel"]),
        np.asarray(fresh_params["critic"]["params"]["Dense_1"]["kernel"]),
    )

    # Verify shared-backbone PPO with placement_only objective runs cleanly.
    ckpt_dir = tmp_path / "shared_ckpts"
    cfg_shared = build_config(
        preset="smoke",
        overrides={
            **FAST_OVERRIDES,
            "critic_mode": "shared",
            "objective": "placement_only",
            "num_updates": 1,
            "save_interval": 1,
            "pool_fraction": 0.0,
            "checkpoint_dir": str(ckpt_dir),
        },
    )
    train(cfg_shared)
    actor_ckpt = ckpt_dir / "actor_latest.msgpack"
    assert actor_ckpt.exists()
    _, act_fn, meta = load_actor_inference_fn(actor_ckpt, env_id="red_4p")
    assert meta["critic_mode"] == "shared"
    state = env.init(jax.random.PRNGKey(5))
    action = int(act_fn(state, jax.random.PRNGKey(6)))
    assert bool(state.legal_action_mask[action])


def test_full_resume_restores_optimizer_and_opponent_pool(tmp_path: Path, capsys):
    ckpt_dir = tmp_path / "resume_ckpts"
    cfg1 = build_config(
        preset="smoke",
        overrides={
            **FAST_OVERRIDES,
            "critic_mode": "fused_oracle",
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "num_updates": 2,
            "save_interval": 1,
            "pool_fraction": 0.5,
            "pool_snapshot_interval": 1,
            "checkpoint_dir": str(ckpt_dir),
        },
    )
    train(cfg1)
    assert (ckpt_dir / "ckpt_000002.msgpack").exists()
    assert (ckpt_dir / "ckpt_latest.msgpack").exists()
    assert (ckpt_dir / "opt_latest.msgpack").exists()
    assert (ckpt_dir / "actor_000001.msgpack").exists()
    assert (ckpt_dir / "actor_000002.msgpack").exists()

    # Resume from step 2 for 1 additional update -> should produce step 3 and restore opt_state + 2 pool snapshots.
    capsys.readouterr()
    cfg2 = cfg1.model_copy(
        update={
            "resume_from": str(ckpt_dir / "ckpt_000002.msgpack"),
            "num_updates": 1,
            "save_interval": 1,
        }
    )
    train(cfg2)
    out = capsys.readouterr().out
    assert "opt_state=restored" in out
    assert "Restored 2/16 historical opponent pool snapshots" in out
    assert (ckpt_dir / "ckpt_000003.msgpack").exists()


def test_sample_opponent_index_linear_recency_and_rolling_actor_restore(tmp_path: Path):
    rng = random.Random(42)
    assert sample_opponent_index(1, rng, "linear") == 0

    counts = np.zeros(4, dtype=np.int64)
    n_samples = 10_000
    for _ in range(n_samples):
        counts[sample_opponent_index(4, rng, "linear")] += 1
    freqs = counts / n_samples
    np.testing.assert_allclose(freqs, np.array([0.1, 0.2, 0.3, 0.4]), atol=0.02)

    # list_actor_snapshots includes rolling actor_latest.msgpack when strictly newer...
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    (snap_dir / "actor_000002.msgpack").write_bytes(b"ok")
    (snap_dir / "actor_000002.json").write_text(json.dumps({"step": 2}), encoding="utf-8")
    (snap_dir / "actor_latest.msgpack").write_bytes(b"ok")
    (snap_dir / "actor_latest.json").write_text(json.dumps({"step": 5}), encoding="utf-8")
    found = list_actor_snapshots(snap_dir)
    assert [(s, p.name) for s, p in found] == [(2, "actor_000002.msgpack"), (5, "actor_latest.msgpack")]

    # ...and deduplicates when actor_latest.msgpack has the same step as a numbered snapshot.
    (snap_dir / "actor_latest.json").write_text(json.dumps({"step": 2}), encoding="utf-8")
    deduped = list_actor_snapshots(snap_dir)
    assert [(s, p.name) for s, p in deduped] == [(2, "actor_000002.msgpack")]


def test_resume_across_minibatch_size_aligns_lr_schedule_and_restores_rolling_pool(tmp_path: Path, capsys):
    ckpt_dir = tmp_path / "mb_resume_ckpts"
    cfg1 = build_config(
        preset="smoke",
        overrides={
            **FAST_OVERRIDES,
            "critic_mode": "fused_oracle",
            "oracle_channels": 16,
            "oracle_blocks": 1,
            "minibatch_size": 16,
            "num_updates": 2,
            "save_interval": 10,
            "rolling_save_interval": 1,
            "pool_fraction": 0.5,
            "pool_snapshot_interval": 1,
            "switch_at": 3,
            "lr": 1e-3,
            "lr_final": 1e-4,
            "checkpoint_dir": str(ckpt_dir),
        },
    )
    train(cfg1)
    assert (ckpt_dir / "ckpt_latest.msgpack").exists()
    assert (ckpt_dir / "opt_latest.msgpack").exists()
    assert (ckpt_dir / "actor_latest.msgpack").exists()
    assert not (ckpt_dir / "actor_000001.msgpack").exists()

    # Resume from step=2 for 1 update (step 2 -> 3) with half the minibatch_size (16 -> 8) and linear pool sampling.
    capsys.readouterr()
    cfg2 = cfg1.model_copy(
        update={
            "resume_from": str(ckpt_dir / "ckpt_latest.msgpack"),
            "minibatch_size": 8,
            "pool_sampling": "linear",
            "num_updates": 1,
            "save_interval": 1,
        }
    )
    train(cfg2)
    out = capsys.readouterr().out
    assert "opt_state=restored" in out
    assert "Restored 1/16 historical opponent pool snapshots" in out

    env = mahjax.make("red_4p", round_mode="single", order_points=[0, 0, 0, 0])
    models = build_models(cfg2, env.num_actions, dtype=jnp.float32)
    params = models.init_params(jax.random.PRNGKey(0))
    tx = optax.chain(optax.clip_by_global_norm(cfg2.max_grad_norm), optax.adamw(lambda s: s, eps=1e-5))
    template_opt_state = TrainState.create(apply_fn=models.apply_both, params=params, tx=tx).opt_state
    saved_opt = load_optimizer_state(ckpt_dir, template_opt_state, expected_step=3)
    assert saved_opt is not None

    adam_states = [
        node
        for node in jax.tree.leaves(saved_opt, is_leaf=lambda x: isinstance(x, optax.ScaleByAdamState))
        if isinstance(node, optax.ScaleByAdamState)
    ]
    sched_states = [
        node
        for node in jax.tree.leaves(saved_opt, is_leaf=lambda x: isinstance(x, optax.ScaleByScheduleState))
        if isinstance(node, optax.ScaleByScheduleState)
    ]
    assert len(adam_states) == 1
    assert len(sched_states) == 1
    assert int(sched_states[0].count) == 3 * (4 * 8 // 8)  # 12
    assert int(adam_states[0].count) == 2 * 2 + 1 * 4  # 8
