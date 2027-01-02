"""Checkpoint saving, loading, and cross-stage actor transfer utilities."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import mahjax
from flax import serialization

from moji.config import TrainConfig
from moji.features import PUBLIC_CHANNELS, extract_public_features
from moji.network import (
    FUSED_ACTOR_KEYS,
    FusedPolicyNet,
    PolicyNet,
    SharedActorCritic,
    build_models,
    extract_fused_actor_params,
)


def _meta_path(path: Path) -> Path:
    return path.with_suffix(".json")


def _write_meta(path: Path, meta: dict[str, Any]) -> None:
    tmp = _meta_path(path).with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, _meta_path(path))


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _build_base_meta(step: int, cfg: TrainConfig) -> dict[str, Any]:
    return {
        "step": int(step),
        "arch": cfg.arch,
        "critic_mode": cfg.critic_mode,
        "channels": int(cfg.channels),
        "blocks": int(cfg.blocks),
        "oracle_channels": int(cfg.oracle_channels),
        "oracle_blocks": int(cfg.oracle_blocks),
        "deltanet_layers": int(cfg.deltanet_layers),
        "deltanet_dim": int(cfg.deltanet_dim),
        "deltanet_heads": int(cfg.deltanet_heads),
        "deltanet_tile_dim": int(cfg.deltanet_tile_dim),
        "d_model": int(cfg.d_model),
        "num_layers": int(cfg.num_layers),
        "num_heads": int(cfg.num_heads),
        "num_kv_heads": int(cfg.num_kv_heads),
        "ffn_mult": float(cfg.ffn_mult),
        "stem_channels": int(cfg.stem_channels),
        "stem_blocks": int(cfg.stem_blocks),
        "seq_chunk_len": int(cfg.seq_chunk_len),
        "tile_skip": bool(cfg.tile_skip),
        "tile_cross_attn": bool(cfg.tile_cross_attn),
        "num_bins": int(cfg.num_bins),
        "env": cfg.env,
        "round_mode": cfg.round_mode,
        "order_points": list(cfg.order_points),
        "objective": cfg.objective,
    }


def save_checkpoint(
    checkpoint_dir: str | Path,
    step: int,
    full_params: Any,
    actor_params: Any,
    cfg: TrainConfig,
) -> tuple[Path, Path]:
    """Save full training params (numbered + rolling latest) and standalone actor weights with JSON metadata."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_meta = _build_base_meta(step, cfg)
    full_bytes = serialization.to_bytes(jax.device_get(full_params))
    full_meta = {**base_meta, "kind": "full"}
    actor_bytes = serialization.to_bytes(jax.device_get(actor_params))
    actor_meta = {**base_meta, "kind": "actor"}

    full_path = ckpt_dir / f"ckpt_{step:06d}.msgpack"
    _write_bytes_atomic(full_path, full_bytes)
    _write_meta(full_path, full_meta)

    actor_path = ckpt_dir / f"actor_{step:06d}.msgpack"
    _write_bytes_atomic(actor_path, actor_bytes)
    _write_meta(actor_path, actor_meta)

    latest_actor_path = ckpt_dir / "actor_latest.msgpack"
    _write_bytes_atomic(latest_actor_path, actor_bytes)
    _write_meta(latest_actor_path, actor_meta)

    # Write ckpt_latest last so it acts as the transactional resume marker.
    ckpt_latest_path = ckpt_dir / "ckpt_latest.msgpack"
    _write_bytes_atomic(ckpt_latest_path, full_bytes)
    _write_meta(ckpt_latest_path, full_meta)

    return full_path, actor_path


def save_optimizer_state(checkpoint_dir: str | Path, step: int, opt_state: Any) -> Path:
    """Save rolling optimizer state (`opt_latest.msgpack` + metadata) for seamless preemption resume."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    opt_path = ckpt_dir / "opt_latest.msgpack"
    _write_bytes_atomic(opt_path, serialization.to_bytes(jax.device_get(opt_state)))
    _write_meta(opt_path, {"step": int(step), "kind": "optimizer"})
    return opt_path


def save_env_state(checkpoint_dir: str | Path, step: int, env_state: Any) -> Path:
    """Save rolling live environment states (`env_latest.msgpack` + metadata) for zero-loss resume."""
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    env_path = ckpt_dir / "env_latest.msgpack"
    _write_bytes_atomic(env_path, serialization.to_bytes(jax.device_get(env_state)))
    _write_meta(env_path, {"step": int(step), "kind": "env_state"})
    return env_path


def save_rolling_checkpoint(
    checkpoint_dir: str | Path,
    step: int,
    full_params: Any,
    actor_params: Any,
    cfg: TrainConfig,
    *,
    opt_state: Any | None = None,
    env_state: Any | None = None,
) -> Path:
    """Save transactional rolling resume bundle without adding numbered archive files.

    Writes `opt_latest` -> `env_latest` -> `actor_latest` -> `ckpt_latest` last so
    `ckpt_latest.json` acts as the atomic commit marker for `step`.
    """
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if opt_state is not None:
        save_optimizer_state(ckpt_dir, step, opt_state)
    if env_state is not None:
        save_env_state(ckpt_dir, step, env_state)

    base_meta = _build_base_meta(step, cfg)
    actor_bytes = serialization.to_bytes(jax.device_get(actor_params))
    actor_latest_path = ckpt_dir / "actor_latest.msgpack"
    _write_bytes_atomic(actor_latest_path, actor_bytes)
    _write_meta(actor_latest_path, {**base_meta, "kind": "actor"})

    full_bytes = serialization.to_bytes(jax.device_get(full_params))
    ckpt_latest_path = ckpt_dir / "ckpt_latest.msgpack"
    _write_bytes_atomic(ckpt_latest_path, full_bytes)
    _write_meta(ckpt_latest_path, {**base_meta, "kind": "full"})
    return ckpt_latest_path


def load_optimizer_state(
    checkpoint_dir_or_file: str | Path,
    target_opt_state: Any,
    expected_step: int,
) -> Any | None:
    """Restore `opt_latest.msgpack` if present in `checkpoint_dir_or_file` and matching `expected_step`."""
    p = Path(checkpoint_dir_or_file)
    ckpt_dir = p if p.is_dir() else p.parent
    opt_path = ckpt_dir / "opt_latest.msgpack"
    if not opt_path.exists():
        return None
    meta = read_metadata(opt_path)
    if int(meta.get("step", -1)) != int(expected_step):
        return None
    try:
        return serialization.from_bytes(target_opt_state, opt_path.read_bytes())
    except Exception:
        return None


def load_env_state(
    checkpoint_dir_or_file: str | Path,
    target_env_state: Any,
    expected_step: int,
) -> Any | None:
    """Restore `env_latest.msgpack` if present, matching `expected_step`, and matching leaf shapes/dtypes."""
    p = Path(checkpoint_dir_or_file)
    ckpt_dir = p if p.is_dir() else p.parent
    env_path = ckpt_dir / "env_latest.msgpack"
    if not env_path.exists():
        return None
    meta = read_metadata(env_path)
    if int(meta.get("step", -1)) != int(expected_step):
        return None
    try:
        restored = serialization.from_bytes(target_env_state, env_path.read_bytes())
        target_leaves = jax.tree.leaves(target_env_state)
        restored_leaves = jax.tree.leaves(restored)
        if len(target_leaves) != len(restored_leaves):
            return None
        for tgt, rst in zip(target_leaves, restored_leaves):
            if getattr(tgt, "shape", None) != getattr(rst, "shape", None) or getattr(
                tgt, "dtype", None
            ) != getattr(rst, "dtype", None):
                return None
        return restored
    except Exception:
        return None


_NUM_CKPT_RE = re.compile(r"^ckpt_(\d+)\.msgpack$")
_NUM_ACTOR_RE = re.compile(r"^actor_(\d+)\.msgpack$")


def find_latest_full_checkpoint(checkpoint_dir: str | Path) -> tuple[Path, int] | None:
    """Return `(path, step)` for the highest-step valid full checkpoint in `checkpoint_dir`."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for path in ckpt_dir.glob("ckpt_*.msgpack"):
        if path.stat().st_size <= 0:
            continue
        meta = read_metadata(path)
        m = _NUM_CKPT_RE.match(path.name)
        if "step" in meta:
            step = int(meta["step"])
        elif m is not None:
            step = int(m.group(1))
        else:
            continue
        # Prefer numbered checkpoint on equal step over rolling ckpt_latest.msgpack.
        if best is None or step > best[0] or (step == best[0] and m is not None):
            best = (step, path)
    if best is None:
        return None
    return best[1], best[0]


def list_actor_snapshots(checkpoint_dir: str | Path, max_step: int | None = None) -> list[tuple[int, Path]]:
    """Return `actor_XXXXXX.msgpack` (plus rolling `actor_latest.msgpack` if newer) sorted ascending by step."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    seen_steps: set[int] = set()
    for path in ckpt_dir.glob("actor_*.msgpack"):
        m = _NUM_ACTOR_RE.match(path.name)
        if m is None or path.stat().st_size <= 0:
            continue
        step = int(m.group(1))
        if max_step is not None and step > max_step:
            continue
        found.append((step, path))
        seen_steps.add(step)

    latest_path = ckpt_dir / "actor_latest.msgpack"
    if latest_path.exists() and latest_path.stat().st_size > 0:
        meta = read_metadata(latest_path)
        if "step" in meta:
            step = int(meta["step"])
            if step > 0 and (max_step is None or step <= max_step) and step not in seen_steps:
                found.append((step, latest_path))

    found.sort(key=lambda item: item[0])
    return found


def read_metadata(checkpoint_path: str | Path) -> dict[str, Any]:
    """Read companion JSON metadata if it exists next to the checkpoint."""
    meta_file = _meta_path(Path(checkpoint_path))
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))
    return {}


def _is_shared_param_tree(params: Any) -> bool:
    if not isinstance(params, dict):
        return False
    inner = params.get("params", {})
    return isinstance(inner, dict) and "Dense_2" in inner and "Dense_3" in inner


def _is_fused_param_tree(params: Any) -> bool:
    if not isinstance(params, dict):
        return False
    inner = params.get("params", {})
    return isinstance(inner, dict) and all(k in inner for k in FUSED_ACTOR_KEYS)


def load_actor_inference_fn(
    checkpoint_path: str | Path,
    env_id: str | None = None,
) -> tuple[Callable[[dict[str, Any]], jax.Array], Callable[[Any, jax.Array], jax.Array], dict[str, Any]]:
    """Load actor weights in float32 and return `(policy_fn, act_fn, metadata)`.

    - `policy_fn(obs_batch)` maps batched Mahjax obs dicts to logits `(batch, num_actions)`.
    - `act_fn(state, key)` plays one state greedily using masked argmax (for Mahjax UI).
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    meta = read_metadata(path)
    resolved_env_id = env_id or meta.get("env", "red_4p")
    env = mahjax.make(resolved_env_id)
    num_actions = env.num_actions

    restored = serialization.msgpack_restore(path.read_bytes())
    arch = meta.get("arch", "resnet")

    if arch in ("hybrid_deltanet", "seq_transformer"):
        actor_params = extract_fused_actor_params(restored) if _is_fused_param_tree(restored) else restored
        cfg_fields: dict[str, Any] = {
            "arch": arch,
            "critic_mode": meta.get("critic_mode", "fused_oracle"),
            "env": resolved_env_id,
            "dtype": "float32",
        }
        for key in (
            "channels",
            "blocks",
            "oracle_channels",
            "oracle_blocks",
            "deltanet_layers",
            "deltanet_dim",
            "deltanet_heads",
            "deltanet_tile_dim",
            "d_model",
            "num_layers",
            "num_heads",
            "num_kv_heads",
            "ffn_mult",
            "stem_channels",
            "stem_blocks",
            "seq_chunk_len",
            "tile_skip",
            "tile_cross_attn",
            "num_bins",
        ):
            if key in meta:
                cfg_fields[key] = meta[key]
        cfg = TrainConfig(**cfg_fields)
        models = build_models(cfg, num_actions, dtype=jnp.float32)

        # Validate parameter tree eagerly on load against a single dummy env state.
        dummy_obs = jax.tree.map(lambda x: x[None], env.observe(env.init(jax.random.PRNGKey(0))))
        _ = models.apply_actor(actor_params, models.extract_actor_input(dummy_obs, jnp.float32))

        def policy_fn(obs_batch: dict[str, Any]) -> jax.Array:
            actor_in = models.extract_actor_input(obs_batch, jnp.float32)
            return models.apply_actor(actor_params, actor_in)

        @jax.jit
        def act_fn(state: Any, key: jax.Array) -> jax.Array:
            del key
            obs_b = jax.tree.map(lambda x: x[None], env.observe(state))
            logits = policy_fn(obs_b)[0]
            return jnp.argmax(jnp.where(state.legal_action_mask, logits, -jnp.inf)).astype(jnp.int32)

        return policy_fn, act_fn, meta

    if isinstance(restored, dict) and "actor" in restored and "critic" in restored:
        actor_params = restored["actor"]
        critic_mode = meta.get("critic_mode", "oracle")
    elif _is_fused_param_tree(restored):
        actor_params = extract_fused_actor_params(restored)
        critic_mode = meta.get("critic_mode", "fused_oracle")
    else:
        actor_params = restored
        critic_mode = meta.get("critic_mode", "shared" if _is_shared_param_tree(actor_params) else "oracle")

    channels = int(meta.get("channels", 256))
    blocks = int(meta.get("blocks", 9))
    num_bins = int(meta.get("num_bins", 193))

    if critic_mode == "fused_oracle" or _is_fused_param_tree(actor_params):
        fused_policy = FusedPolicyNet(
            num_actions=num_actions,
            channels=channels,
            blocks=blocks,
            dtype=jnp.float32,
        )
        _ = fused_policy.apply(actor_params, jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=jnp.float32))

        def _forward_logits(x: jax.Array) -> jax.Array:
            return fused_policy.apply(actor_params, x)
    elif critic_mode == "shared" or _is_shared_param_tree(actor_params):
        shared = SharedActorCritic(
            num_actions=num_actions,
            num_bins=num_bins,
            channels=channels,
            blocks=blocks,
            dtype=jnp.float32,
        )
        _ = shared.apply(actor_params, jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=jnp.float32))

        def _forward_logits(x: jax.Array) -> jax.Array:
            return shared.apply(actor_params, x)[0]
    else:
        policy = PolicyNet(
            num_actions=num_actions,
            channels=channels,
            blocks=blocks,
            dtype=jnp.float32,
        )
        _ = policy.apply(actor_params, jnp.zeros((1, 34, PUBLIC_CHANNELS), dtype=jnp.float32))

        def _forward_logits(x: jax.Array) -> jax.Array:
            return policy.apply(actor_params, x)

    def policy_fn(obs_batch: dict[str, Any]) -> jax.Array:
        x = jax.vmap(extract_public_features)(obs_batch)
        return _forward_logits(x)

    @jax.jit
    def act_fn(state: Any, key: jax.Array) -> jax.Array:
        del key
        obs = env.observe(state)
        logits = _forward_logits(extract_public_features(obs)[None])[0]
        return jnp.argmax(jnp.where(state.legal_action_mask, logits, -jnp.inf)).astype(jnp.int32)

    return policy_fn, act_fn, meta


def load_params_for_resume(resume_path: str | Path, target_params: Any, critic_mode: str) -> tuple[Any, int, str]:
    """Restore full checkpoint params or transfer actor-only weights into `target_params`.

    Returns `(loaded_params, start_step, mode_description)`.
    """
    path = Path(resume_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")

    meta = read_metadata(path)
    raw = path.read_bytes()
    start_step = int(meta.get("step", 0))

    try:
        loaded = serialization.from_bytes(target_params, raw)
        return loaded, start_step, "full_resume"
    except Exception:
        if critic_mode not in ("oracle", "fused_oracle") and not _is_fused_param_tree(target_params):
            raise

    restored = serialization.msgpack_restore(raw)
    if _is_fused_param_tree(target_params):
        if not _is_fused_param_tree(restored):
            raise ValueError(f"Checkpoint {path} is not compatible with PublicTrunk actor transfer")
        actor_candidate = extract_fused_actor_params(restored)
        target_actor = extract_fused_actor_params(target_params)
        new_actor = serialization.from_bytes(target_actor, serialization.to_bytes(actor_candidate))
        merged_inner = dict(target_params["params"])
        for k in FUSED_ACTOR_KEYS:
            merged_inner[k] = new_actor["params"][k]
        return {"params": merged_inner}, 0, "actor_transfer"

    # Legacy standalone oracle actor transfer (keep freshly initialized critic).
    if isinstance(restored, dict) and "actor" in restored and "critic" in restored:
        actor_candidate = restored["actor"]
    else:
        actor_candidate = restored

    actor_bytes = serialization.to_bytes(actor_candidate)
    new_actor = serialization.from_bytes(target_params["actor"], actor_bytes)
    merged = {"actor": new_actor, "critic": target_params["critic"]}
    return merged, 0, "actor_transfer"
