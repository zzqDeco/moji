"""End-to-end Google Colab training runner with G4 optimization and crash-safe GPU keep-alive."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Configure XLA memory fraction before importing JAX so Colab G4 (96 GB) is utilized cleanly.
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mahjax  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from moji.checkpoint import find_latest_full_checkpoint  # noqa: E402
from moji.config import PRESETS, TrainConfig, build_config  # noqa: E402
from moji.evaluate import evaluate_duplicate, export_html_replay, load_agent  # noqa: E402
from moji.train import TrainingInterrupted, train  # noqa: E402

_XLA_CACHE_DIR = os.environ.get("MOJI_XLA_CACHE_DIR", "/tmp/moji_xla_cache")
try:
    jax.config.update("jax_compilation_cache_dir", _XLA_CACHE_DIR)
except Exception:
    pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _query_gpu_summary() -> str | None:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip().replace("\n", " | ")
    return text or None


def detect_colab_preset() -> str:
    """Pick the best training preset for the active JAX accelerator."""
    backend = jax.default_backend()
    if backend not in ("gpu", "tpu"):
        return "smoke"
    dev = jax.devices()[0]
    kind = getattr(dev, "device_kind", "").lower()
    if any(tag in kind for tag in ("rtx pro 6000", "blackwell", "b200", "gb200", "g4")):
        return "colab_g4"
    try:
        mem_stats = dev.memory_stats() or {}
        if mem_stats.get("bytes_limit", 0) >= 80 * (1024**3):
            return "colab_g4"
    except Exception:
        pass
    if "a100" in kind or "h100" in kind:
        return "colab_a100"
    if "l4" in kind:
        return "colab_l4"
    if "t4" in kind:
        return "colab_t4"
    return "single_gpu"


def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "resource_exhausted" in msg or "out of memory" in msg


def _train_with_oom_backoff(cfg: TrainConfig, train_fn=train) -> TrainConfig:
    """Run training, automatically stepping `num_envs` down if GPU VRAM is exhausted."""
    current = cfg
    backoff_ladder = (12288, 8192, 4096)
    while True:
        try:
            train_fn(current)
            return current
        except Exception as exc:
            if not _is_oom_error(exc) or current.num_envs <= 4096:
                raise
            candidates = [n for n in backoff_ladder if n < current.num_envs]
            if not candidates:
                raise
            new_envs = candidates[0]
            new_mb = min(current.minibatch_size, new_envs)
            print(
                f"[moji-colab] OOM at num_envs={current.num_envs} ({exc!r}); "
                f"clearing caches and retrying with num_envs={new_envs}, minibatch_size={new_mb}",
                flush=True,
            )
            jax.clear_caches()
            current = current.model_copy(update={"num_envs": new_envs, "minibatch_size": new_mb})


def keep_alive_loop(
    save_dir: Path,
    status_label: str,
    *,
    interval_sec: float = 45.0,
    max_ticks: int | None = None,
) -> int:
    """Keep both the Colab Jupyter kernel and JAX accelerator active until stopped.

    Stops cleanly when `save_dir/STOP_KEEP_ALIVE` exists, when `max_ticks` is reached,
    or on KeyboardInterrupt.
    """
    stop_file = save_dir / "STOP_KEEP_ALIVE"
    heartbeat_path = save_dir / "heartbeat.json"
    backend = jax.default_backend()
    device_names = [getattr(d, "device_kind", str(d)) for d in jax.devices()]

    @jax.jit
    def _pulse(x: jax.Array) -> jax.Array:
        return (x @ x).sum()

    buf = jnp.ones((64, 64), dtype=jnp.float32) * 0.01
    # Warm up JIT once before entering the heartbeat loop.
    _ = float(_pulse(buf).block_until_ready())

    tick = 0
    try:
        while True:
            if stop_file.exists():
                print(f"[KEEP-ALIVE] Detected {stop_file}; exiting cleanly.", flush=True)
                break
            if max_ticks is not None and tick >= max_ticks:
                break

            tick += 1
            checksum = float(_pulse(buf).block_until_ready())
            now_iso = datetime.now(timezone.utc).isoformat()
            gpu_summary = _query_gpu_summary()
            payload: dict[str, Any] = {
                "tick": tick,
                "utc_time": now_iso,
                "status": status_label,
                "backend": backend,
                "devices": device_names,
                "pulse": checksum,
            }
            if gpu_summary is not None:
                payload["gpu"] = gpu_summary
            _write_json_atomic(heartbeat_path, payload)
            gpu_note = f" gpu=[{gpu_summary}]" if gpu_summary else ""
            print(
                f"[KEEP-ALIVE tick={tick} {now_iso}] status={status_label} backend={backend}{gpu_note} "
                "— holding Colab runtime alive (touch STOP_KEEP_ALIVE or interrupt cell to stop)",
                flush=True,
            )
            if max_ticks is not None and tick >= max_ticks:
                break
            time.sleep(interval_sec)
    except KeyboardInterrupt:
        print("\n[KEEP-ALIVE] Interrupted by user; exiting.", flush=True)
    return tick


def _parse_overrides(raw_overrides: Sequence[str]) -> dict[str, Any]:
    if not raw_overrides:
        return {}
    obj = OmegaConf.to_object(OmegaConf.from_cli(list(raw_overrides)))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected key=value overrides, got {type(obj).__name__}")
    return obj


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run 1- or 2-stage moji pure-RL training on Colab with crash-safe keep-alive."
    )
    parser.add_argument(
        "--preset",
        default="auto",
        choices=["auto", *sorted(PRESETS)],
        help="Training preset ('auto' detects G4/Blackwell, A100, L4, T4, or CPU).",
    )
    parser.add_argument(
        "--save-dir",
        default="/content/drive/MyDrive/moji/runs/default",
        help="Directory for checkpoints, run_status.json, final_eval.json, replay.html, and heartbeat.json.",
    )
    parser.add_argument(
        "--stage1-updates",
        type=int,
        default=400,
        help="Single-round warmup updates before Stage 2 hanchan (0 skips Stage 1).",
    )
    parser.add_argument(
        "--stage2-updates",
        type=int,
        default=None,
        help="Override Stage 2 num_updates from the chosen preset.",
    )
    parser.add_argument(
        "--final-eval-seeds",
        type=int,
        default=250,
        help="Duplicate wall seeds for final eval vs rule_based (total games = 4 * seeds).",
    )
    parser.add_argument(
        "--auto-resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically resume from the latest full checkpoint found under save-dir/stage2 or stage1.",
    )
    parser.add_argument(
        "--keep-alive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the Colab GPU and Jupyter kernel alive after training completes or fails.",
    )
    parser.add_argument(
        "--keep-alive-interval",
        type=float,
        default=45.0,
        help="Seconds between keep-alive GPU pulses and stdout heartbeats.",
    )
    parser.add_argument(
        "--max-keep-alive-ticks",
        type=int,
        default=None,
        help="Optional maximum number of heartbeat ticks (default: infinite until stopped).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional OmegaConf key=value overrides forwarded to TrainConfig.",
    )
    args = parser.parse_args(argv)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    preset = detect_colab_preset() if args.preset == "auto" else args.preset
    overrides = _parse_overrides(args.overrides)
    status_path = save_dir / "run_status.json"

    status_label = "running"
    captured_error: BaseException | None = None
    started_at = datetime.now(timezone.utc).isoformat()
    gpu_summary = _query_gpu_summary()
    _write_json_atomic(
        status_path,
        {
            "status": status_label,
            "preset": preset,
            "started_at": started_at,
            "backend": jax.default_backend(),
            "devices": [getattr(d, "device_kind", str(d)) for d in jax.devices()],
            "gpu": gpu_summary,
            "stage1_updates": args.stage1_updates,
            "stage2_updates": args.stage2_updates,
            "overrides": overrides,
        },
    )
    print(
        f"[moji-colab] preset={preset} save_dir={save_dir} keep_alive={args.keep_alive}"
        + (f" gpu=[{gpu_summary}]" if gpu_summary else ""),
        flush=True,
    )

    active_stage_dir = save_dir / "stage2"
    try:
        stage1_dir = save_dir / "stage1"
        stage2_dir = save_dir / "stage2"
        resume_from: str | None = overrides.pop("resume_from", None)
        s2_resumed_step: int | None = None

        if args.auto_resume and resume_from is None:
            s2_found = find_latest_full_checkpoint(stage2_dir)
            if s2_found is not None:
                s2_ckpt_path, s2_resumed_step = s2_found
                resume_from = str(s2_ckpt_path)
                print(
                    f"[moji-colab] Auto-resume detected Stage 2 checkpoint {s2_ckpt_path} "
                    f"(step={s2_resumed_step}); skipping Stage 1.",
                    flush=True,
                )

        if args.stage1_updates > 0 and resume_from is None:
            s1_done_step = 0
            s1_resume: str | None = None
            if args.auto_resume:
                s1_found = find_latest_full_checkpoint(stage1_dir)
                if s1_found is not None:
                    s1_ckpt_path, s1_done_step = s1_found
                    s1_resume = str(s1_ckpt_path)
                    print(
                        f"[moji-colab] Auto-resume detected Stage 1 checkpoint {s1_ckpt_path} "
                        f"(step={s1_done_step}).",
                        flush=True,
                    )
            s1_remaining = max(0, args.stage1_updates - s1_done_step)
            if s1_remaining > 0:
                s1_overrides = {
                    **overrides,
                    "round_mode": "single",
                    "order_points": [0, 0, 0, 0],
                    "num_updates": s1_remaining,
                    "switch_at": max(1, int(args.stage1_updates * 0.8)),
                    "save_interval": min(int(overrides.get("save_interval", 200)), s1_remaining),
                    "checkpoint_dir": str(stage1_dir),
                }
                if s1_resume is not None:
                    s1_overrides["resume_from"] = s1_resume
                s1_cfg = build_config(preset=preset, overrides=s1_overrides)
                print(
                    f"[moji-colab] Starting Stage 1 (single-round warmup, {s1_remaining} remaining updates "
                    f"from step {s1_done_step}/{args.stage1_updates})",
                    flush=True,
                )
                active_stage_dir = stage1_dir
                _train_with_oom_backoff(s1_cfg)
            resume_from = str(stage1_dir / "actor_latest.msgpack")

        s2_overrides = dict(overrides)
        base_s2_cfg = build_config(preset=preset, overrides=overrides)
        target_s2_updates = args.stage2_updates if args.stage2_updates is not None else base_s2_cfg.num_updates
        if s2_resumed_step is not None:
            s2_remaining = max(0, target_s2_updates - s2_resumed_step)
            s2_overrides["num_updates"] = s2_remaining
            s2_overrides["switch_at"] = max(1, int(target_s2_updates * 0.8))
        elif args.stage2_updates is not None:
            s2_overrides["num_updates"] = args.stage2_updates
            s2_overrides["switch_at"] = max(1, int(args.stage2_updates * 0.8))
        s2_overrides.setdefault("round_mode", "half")
        s2_overrides["checkpoint_dir"] = str(stage2_dir)
        if resume_from is not None:
            s2_overrides["resume_from"] = resume_from
        s2_cfg = build_config(preset=preset, overrides=s2_overrides)
        if s2_cfg.num_updates > 0:
            print(
                f"[moji-colab] Starting Stage 2 (round_mode={s2_cfg.round_mode}, {s2_cfg.num_updates} updates, "
                f"resume_from={s2_cfg.resume_from})",
                flush=True,
            )
            active_stage_dir = stage2_dir
            s2_cfg = _train_with_oom_backoff(s2_cfg)
        else:
            print(
                f"[moji-colab] Stage 2 already reached target {target_s2_updates} updates "
                f"(step={s2_resumed_step}); proceeding to final evaluation.",
                flush=True,
            )

        final_ckpt = stage2_dir / "actor_latest.msgpack"
        eval_payload: dict[str, Any] = {}
        if args.final_eval_seeds > 0:
            eval_env = mahjax.make(s2_cfg.env, round_mode=s2_cfg.round_mode, order_points=s2_cfg.order_points)
            focal_fn, focal_obs, focal_label = load_agent(str(final_ckpt), s2_cfg.env)
            opp_fn, opp_obs, opp_label = load_agent("rule_based", s2_cfg.env)
            eval_res = evaluate_duplicate(
                eval_env,
                focal_fn,
                focal_obs,
                opp_fn,
                opp_obs,
                num_seeds=args.final_eval_seeds,
                batch_seeds=min(args.final_eval_seeds, 128),
                seed=s2_cfg.seed,
            )
            print(eval_res.format_summary(label=f"FINAL {focal_label} vs {opp_label}"), flush=True)
            eval_payload = asdict(eval_res)
            _write_json_atomic(save_dir / "final_eval.json", eval_payload)

            replay_path = export_html_replay(
                eval_env,
                focal_fn,
                focal_obs,
                opp_fn,
                opp_obs,
                save_dir / "replay.html",
                seed=s2_cfg.seed,
            )
            print(f"[moji-colab] Saved HTML replay: {replay_path}", flush=True)

        status_label = "completed"
        _write_json_atomic(
            status_path,
            {
                "status": status_label,
                "preset": preset,
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "final_checkpoint": str(final_ckpt),
                "final_eval": eval_payload,
            },
        )
    except TrainingInterrupted as intr:
        status_label = "paused"
        _write_json_atomic(
            status_path,
            {
                "status": status_label,
                "preset": preset,
                "started_at": started_at,
                "paused_at": datetime.now(timezone.utc).isoformat(),
                "resumable_step": intr.step,
                "resumable_checkpoint": str(active_stage_dir / "ckpt_latest.msgpack"),
            },
        )
        print(
            f"[moji-colab] Training paused cleanly at step {intr.step}; ready for zero-loss resume.",
            flush=True,
        )
    except Exception as exc:
        status_label = "failed"
        captured_error = exc
        _write_json_atomic(
            status_path,
            {
                "status": status_label,
                "preset": preset,
                "started_at": started_at,
                "failed_at": datetime.now(timezone.utc).isoformat(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        print(f"[moji-colab] Training failed: {exc!r}", flush=True)
    finally:
        if args.keep_alive and status_label != "paused":
            keep_alive_loop(
                save_dir,
                status_label=status_label,
                interval_sec=args.keep_alive_interval,
                max_ticks=args.max_keep_alive_ticks,
            )

    if captured_error is not None:
        raise captured_error


if __name__ == "__main__":
    main()
