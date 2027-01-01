"""Tests for Google Colab runner orchestration and post-training keep-alive loop."""

from __future__ import annotations

import json
from pathlib import Path

from moji.colab_runner import _train_with_oom_backoff, detect_colab_preset, keep_alive_loop
from moji.colab_runner import main as colab_main
from moji.config import build_config, validate_for_devices


def test_colab_g4_preset_and_oom_backoff():
    cfg = build_config("colab_g4")
    validate_for_devices(cfg, 1)
    assert cfg.critic_mode == "fused_oracle"
    assert cfg.oracle_dropout == 0.25
    assert cfg.num_envs == 8192
    assert cfg.minibatch_size == 4096
    assert cfg.microbatch_size == 2048
    assert cfg.ppo_epochs == 1
    assert cfg.channels == 320
    assert cfg.blocks == 10
    assert cfg.dtype == "bfloat16"

    # On macOS CPU CI, auto-detection resolves cleanly to smoke.
    assert detect_colab_preset() == "smoke"

    seen_envs: list[int] = []

    def fake_train(c):
        seen_envs.append(c.num_envs)
        if c.num_envs > 4096:
            raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory while allocating buffer")

    used = _train_with_oom_backoff(cfg, train_fn=fake_train)
    assert seen_envs == [8192, 4096]
    assert used.num_envs == 4096
    assert used.minibatch_size == 4096


def test_colab_runner_two_stage_and_keep_alive(tmp_path: Path):
    save_dir = tmp_path / "colab_run"
    colab_main(
        [
            "--preset",
            "smoke",
            "--save-dir",
            str(save_dir),
            "--stage1-updates",
            "1",
            "--stage2-updates",
            "1",
            "--final-eval-seeds",
            "1",
            "--keep-alive",
            "--keep-alive-interval",
            "0.02",
            "--max-keep-alive-ticks",
            "2",
            "channels=16",
            "blocks=1",
            "num_envs=4",
            "num_steps=8",
            "minibatch_size=16",
            "eval_interval=0",
            "pool_fraction=0.0",
        ]
    )

    assert (save_dir / "stage1" / "actor_latest.msgpack").exists()
    assert (save_dir / "stage2" / "actor_latest.msgpack").exists()
    assert (save_dir / "final_eval.json").exists()
    assert (save_dir / "replay.html").exists()

    status = json.loads((save_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "completed"

    heartbeat = json.loads((save_dir / "heartbeat.json").read_text(encoding="utf-8"))
    assert heartbeat["tick"] == 2
    assert heartbeat["status"] == "completed"


def test_keep_alive_stops_on_sentinel(tmp_path: Path):
    save_dir = tmp_path / "sentinel_dir"
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "STOP_KEEP_ALIVE").write_text("stop\n", encoding="utf-8")

    ticks = keep_alive_loop(save_dir, status_label="completed", interval_sec=0.01, max_ticks=10)
    assert ticks == 0


def test_colab_runner_auto_resume_stage2(tmp_path: Path):
    save_dir = tmp_path / "autoresume_run"
    common_args = [
        "--preset",
        "smoke",
        "--save-dir",
        str(save_dir),
        "--stage1-updates",
        "1",
        "--final-eval-seeds",
        "0",
        "--no-keep-alive",
        "--auto-resume",
    ]
    overrides = [
        "channels=16",
        "blocks=1",
        "num_envs=4",
        "num_steps=8",
        "minibatch_size=16",
        "eval_interval=0",
        "save_interval=1",
        "pool_fraction=0.0",
    ]

    # First run: Stage 1 (1 update) + Stage 2 up to step 1 (simulating preemption before target=2).
    colab_main([*common_args, "--stage2-updates", "1", *overrides])
    assert (save_dir / "stage2" / "ckpt_000001.msgpack").exists()
    assert not (save_dir / "stage2" / "ckpt_000002.msgpack").exists()

    # Second run with target=2: must skip Stage 1 and resume Stage 2 from step 1 -> step 2 (not step 3).
    colab_main([*common_args, "--stage2-updates", "2", *overrides])
    assert (save_dir / "stage2" / "ckpt_000002.msgpack").exists()
    assert not (save_dir / "stage2" / "ckpt_000003.msgpack").exists()


def test_colab_runner_anytime_pause_and_exact_resume(tmp_path: Path):
    save_dir = tmp_path / "anytime_pause_run"
    save_dir.mkdir(parents=True, exist_ok=True)
    pause_file = save_dir / "PAUSE_TRAINING"
    pause_file.write_text("pause\n", encoding="utf-8")

    common_args = [
        "--preset",
        "smoke",
        "--save-dir",
        str(save_dir),
        "--stage1-updates",
        "0",
        "--stage2-updates",
        "3",
        "--final-eval-seeds",
        "0",
        "--no-keep-alive",
        "--auto-resume",
    ]
    overrides = [
        "channels=16",
        "blocks=1",
        "num_envs=4",
        "num_steps=8",
        "minibatch_size=16",
        "eval_interval=0",
        "save_interval=100",
        "rolling_save_interval=0",
        "pool_fraction=0.0",
    ]

    # Run 1: PAUSE_TRAINING is set before step 1 ends; must save exact state at step 1 even with save_interval=100.
    colab_main([*common_args, *overrides])
    status1 = json.loads((save_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status1["status"] == "paused"
    assert status1["resumable_step"] == 1
    for stem in ("ckpt_latest", "opt_latest", "env_latest", "actor_latest"):
        assert (save_dir / "stage2" / f"{stem}.msgpack").exists()
        meta = json.loads((save_dir / "stage2" / f"{stem}.json").read_text(encoding="utf-8"))
        assert meta["step"] == 1

    # Run 2: remove PAUSE_TRAINING and auto-resume; must resume from step 1 -> step 3 with zero re-run.
    pause_file.unlink()
    colab_main([*common_args, *overrides])
    status2 = json.loads((save_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status2["status"] == "completed"
    assert (save_dir / "stage2" / "ckpt_000003.msgpack").exists()
    assert not (save_dir / "stage2" / "ckpt_000004.msgpack").exists()
