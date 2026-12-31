"""Vectorized Duplicate Mahjong evaluator and HTML replay exporter."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import jax
import jax.numpy as jnp
import mahjax
import numpy as np
from mahjax.ui import save_html

from moji.checkpoint import load_actor_inference_fn
from moji.ppo import compute_places

TENHOU_7DAN_PT = jnp.array([90.0, 45.0, 0.0, -135.0], dtype=jnp.float32)

AgentFn = Callable[[Any, dict[str, jax.Array] | None, jax.Array], jax.Array]


@dataclass(frozen=True)
class EvalResult:
    total_games: int
    num_seeds: int
    points_mean: float
    points_se: float
    dan_pt_mean: float
    dan_pt_se: float
    place_mean: float
    place_se: float
    place_rates: tuple[float, float, float, float]

    def format_summary(self, label: str = "Eval") -> str:
        p1, p2, p3, p4 = (r * 100.0 for r in self.place_rates)
        return (
            f"[{label}] games={self.total_games} ({self.num_seeds}x4 dup) | "
            f"pts={self.points_mean:+.1f}±{self.points_se:.1f} | "
            f"7dan={self.dan_pt_mean:+.2f}±{self.dan_pt_se:.2f} | "
            f"avg_place={self.place_mean:.3f}±{self.place_se:.3f} | "
            f"1/2/3/4={p1:.1f}/{p2:.1f}/{p3:.1f}/{p4:.1f}%"
        )


def _greedy_masked_argmax(logits: jax.Array, legal_mask: jax.Array) -> jax.Array:
    return jnp.argmax(jnp.where(legal_mask, logits, -jnp.inf), axis=1).astype(jnp.int32)


def _make_policy_agent(policy_fn: Callable[[dict[str, jax.Array]], jax.Array]) -> tuple[AgentFn, bool]:
    def act_batch(state_batch: Any, obs_batch: dict[str, jax.Array] | None, key: jax.Array) -> jax.Array:
        del key
        assert obs_batch is not None
        logits = policy_fn(obs_batch)
        return _greedy_masked_argmax(logits, state_batch.legal_action_mask)

    return act_batch, True


def load_agent(spec: str, env_id: str) -> tuple[AgentFn, bool, str]:
    """Load an agent by builtin name ('rule_based', 'random', 'mahjax_baseline') or checkpoint path."""
    if spec == "rule_based":
        def act_rule(state_batch: Any, obs_batch: dict[str, jax.Array] | None, key: jax.Array) -> jax.Array:
            del obs_batch
            keys = jax.random.split(key, state_batch.current_player.shape[0])
            return jax.vmap(mahjax.rule_based_player)(state_batch, keys).astype(jnp.int32)

        return act_rule, False, "rule_based"

    if spec == "random":
        def act_rand(state_batch: Any, obs_batch: dict[str, jax.Array] | None, key: jax.Array) -> jax.Array:
            del obs_batch
            noise = jax.random.uniform(key, state_batch.legal_action_mask.shape)
            return _greedy_masked_argmax(noise, state_batch.legal_action_mask)

        return act_rand, False, "random"

    if spec == "mahjax_baseline":
        model = mahjax.make_baseline_model("red_4p_ppo_v0")

        def act_base(state_batch: Any, obs_batch: dict[str, jax.Array] | None, key: jax.Array) -> jax.Array:
            del key
            assert obs_batch is not None
            logits, _ = jax.vmap(model)(obs_batch)
            return _greedy_masked_argmax(logits, state_batch.legal_action_mask)

        return act_base, True, "mahjax_baseline(red_4p_ppo_v0)"

    policy_fn, _, meta = load_actor_inference_fn(spec, env_id=env_id)
    act_fn, needs_obs = _make_policy_agent(policy_fn)
    label = f"{Path(spec).name}(step={meta.get('step', '?')})"
    return act_fn, needs_obs, label


def evaluate_duplicate(
    env: Any,
    focal_agent: AgentFn,
    focal_needs_obs: bool,
    opp_agent: AgentFn,
    opp_needs_obs: bool,
    *,
    num_seeds: int = 128,
    batch_seeds: int = 128,
    seed: int = 42,
    max_steps: int = 4096,
) -> EvalResult:
    """Evaluate focal agent (1 seat) vs opponent (3 seats) using Duplicate Mahjong.

    Each seed deals 1 starting wall cloned across 4 tables where the focal agent
    occupies seat 0, 1, 2, and 3 respectively. Subsequent rounds fold the same
    seed key with `(round, honba)` so matching rounds share identical walls.
    Standard errors are computed over the `num_seeds` duplicate-quad means.
    """
    if num_seeds < 1:
        raise ValueError(f"num_seeds must be >= 1, got {num_seeds}")
    batch_seeds = max(1, min(batch_seeds, num_seeds))
    needs_obs = focal_needs_obs or opp_needs_obs
    starting_score = int(env.init(jax.random.PRNGKey(0)).round_state.score[0])

    @jax.jit
    def run_batch(seed_keys: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        n_seeds = seed_keys.shape[0]
        base_state = jax.vmap(env.init)(seed_keys)
        dup_state = jax.tree.map(lambda x: jnp.repeat(x, 4, axis=0), base_state)
        dup_seed_keys = jnp.repeat(seed_keys, 4, axis=0)
        focal_seats = jnp.tile(jnp.arange(4, dtype=jnp.int32), n_seeds)
        batch_idx = jnp.arange(n_seeds * 4, dtype=jnp.int32)

        def cond_fn(carry):
            state, step = carry
            return jnp.any(~(state.terminated | state.truncated)) & (step < max_steps)

        def body_fn(carry):
            state, step = carry
            active = ~(state.terminated | state.truncated)
            obs = jax.vmap(env.observe)(state) if needs_obs else None

            round_keys = jax.vmap(
                lambda sk, r, h: jax.random.fold_in(sk, r * 256 + h)
            )(
                dup_seed_keys,
                state.round_state.round.astype(jnp.int32),
                state.round_state.honba.astype(jnp.int32),
            )
            action_key = jax.random.fold_in(seed_keys[0], step + 1_000_003)
            f_key, o_key = jax.random.split(action_key)

            focal_act = focal_agent(state, obs, f_key)
            opp_act = opp_agent(state, obs, o_key)
            is_focal = state.current_player.astype(jnp.int32) == focal_seats
            action = jnp.where(is_focal, focal_act, opp_act)

            next_state = jax.vmap(env.step)(state, action, round_keys)

            def keep_active(new_leaf: jax.Array, old_leaf: jax.Array) -> jax.Array:
                shape = (active.shape[0],) + (1,) * (new_leaf.ndim - 1)
                return jnp.where(active.reshape(shape), new_leaf, old_leaf)

            state = jax.tree.map(keep_active, next_state, state)
            return state, step + 1

        final_state, _ = jax.lax.while_loop(cond_fn, body_fn, (dup_state, jnp.int32(0)))
        scores = final_state.round_state.score
        init_winds = final_state.round_state.init_wind
        places = jax.vmap(compute_places)(scores, init_winds)
        focal_place = places[batch_idx, focal_seats]
        focal_score = scores[batch_idx, focal_seats].astype(jnp.float32)
        focal_pts = (focal_score - float(starting_score)) * 100.0
        focal_dan = TENHOU_7DAN_PT[focal_place]
        return focal_pts, focal_dan, focal_place

    all_pts = []
    all_dan = []
    all_place = []
    base_key = jax.random.PRNGKey(seed)
    done_seeds = 0
    while done_seeds < num_seeds:
        cur = min(batch_seeds, num_seeds - done_seeds)
        keys = jax.vmap(lambda i: jax.random.fold_in(base_key, i))(
            jnp.arange(done_seeds, done_seeds + cur, dtype=jnp.int32)
        )
        pts, dan, place = run_batch(keys)
        all_pts.append(np.asarray(pts))
        all_dan.append(np.asarray(dan))
        all_place.append(np.asarray(place))
        done_seeds += cur

    pts_arr = np.concatenate(all_pts, axis=0)
    dan_arr = np.concatenate(all_dan, axis=0)
    place_arr = np.concatenate(all_place, axis=0)

    def mean_and_se(values: np.ndarray) -> tuple[float, float]:
        quad_means = values.reshape(num_seeds, 4).mean(axis=1)
        mean = float(quad_means.mean())
        se = float(quad_means.std(ddof=1) / np.sqrt(num_seeds)) if num_seeds > 1 else 0.0
        return mean, se

    pts_mean, pts_se = mean_and_se(pts_arr)
    dan_mean, dan_se = mean_and_se(dan_arr)
    # Convert 0-indexed [0..3] to human 1-indexed [1..4] placement.
    place_mean, place_se = mean_and_se(place_arr.astype(np.float32) + 1.0)
    place_rates = tuple(float((place_arr == p).mean()) for p in range(4))

    return EvalResult(
        total_games=int(pts_arr.shape[0]),
        num_seeds=int(num_seeds),
        points_mean=pts_mean,
        points_se=pts_se,
        dan_pt_mean=dan_mean,
        dan_pt_se=dan_se,
        place_mean=place_mean,
        place_se=place_se,
        place_rates=place_rates,  # type: ignore[arg-type]
    )


def evaluate_policy_inline(
    env: Any,
    policy_fn: Callable[[dict[str, jax.Array]], jax.Array],
    *,
    num_seeds: int = 128,
    seed: int = 42,
) -> EvalResult:
    """Convenience helper for inline evaluation against Mahjax's rule-based player."""
    focal_agent, focal_needs_obs = _make_policy_agent(policy_fn)
    opp_agent, opp_needs_obs, _ = load_agent("rule_based", env.id)
    return evaluate_duplicate(
        env,
        focal_agent,
        focal_needs_obs,
        opp_agent,
        opp_needs_obs,
        num_seeds=num_seeds,
        batch_seeds=min(num_seeds, 128),
        seed=seed,
    )


def export_html_replay(
    env: Any,
    focal_agent: AgentFn,
    focal_needs_obs: bool,
    opp_agent: AgentFn,
    opp_needs_obs: bool,
    output_path: str | Path,
    *,
    seed: int = 0,
    max_steps: int = 512,
) -> Path:
    """Play one full game (focal in seat 0) and save an interactive HTML replay."""
    needs_obs = focal_needs_obs or opp_needs_obs
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    state = env.init(init_key)
    states = [jax.device_get(state)]

    @jax.jit
    def _step_once(st: Any, step_rng: jax.Array) -> Any:
        act_key, env_key = jax.random.split(step_rng)
        b_st = jax.tree.map(lambda x: x[None], st)
        b_obs = jax.vmap(env.observe)(b_st) if needs_obs else None
        f_act = focal_agent(b_st, b_obs, act_key)[0]
        o_act = opp_agent(b_st, b_obs, act_key)[0]
        act = jnp.where(st.current_player == 0, f_act, o_act)
        return env.step(st, act, env_key)

    for _ in range(max_steps):
        if bool(state.terminated | state.truncated):
            break
        key, step_key = jax.random.split(key)
        state = _step_once(state, step_key)
        states.append(jax.device_get(state))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_html(states, str(out))
    return out


def _parse_order_points(raw: str) -> list[int]:
    values = [int(v.strip()) for v in raw.split(",") if v.strip()]
    if len(values) != 4:
        raise argparse.ArgumentTypeError(f"Expected 4 comma-separated ints, got {raw!r}")
    return values


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a moji checkpoint using Duplicate Mahjong.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to .msgpack checkpoint, or 'rule_based' / 'random' / 'mahjax_baseline'.",
    )
    parser.add_argument(
        "--opponent",
        default="rule_based",
        help="Path to .msgpack checkpoint, or 'rule_based' / 'random' / 'mahjax_baseline'.",
    )
    parser.add_argument("--env", default="red_4p", choices=["red_4p", "no_red_4p"])
    parser.add_argument("--round-mode", default="half", choices=["half", "east", "single"])
    parser.add_argument("--order-points", type=_parse_order_points, default=[350, 50, -150, -250])
    parser.add_argument("--seeds", type=int, default=250, help="Duplicate wall seeds (total games = 4 * seeds).")
    parser.add_argument("--batch-seeds", type=int, default=250, help="Wall seeds processed per JIT batch.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed.")
    parser.add_argument("--export-html", default=None, help="Optional path to save one interactive HTML replay.")
    args = parser.parse_args(argv)

    env = mahjax.make(args.env, round_mode=args.round_mode, order_points=args.order_points)
    focal_fn, focal_obs, focal_label = load_agent(args.checkpoint, args.env)
    opp_fn, opp_obs, opp_label = load_agent(args.opponent, args.env)

    result = evaluate_duplicate(
        env,
        focal_fn,
        focal_obs,
        opp_fn,
        opp_obs,
        num_seeds=args.seeds,
        batch_seeds=args.batch_seeds,
        seed=args.seed,
    )
    print(result.format_summary(label=f"{focal_label} vs {opp_label}"))

    if args.export_html:
        replay_path = export_html_replay(
            env,
            focal_fn,
            focal_obs,
            opp_fn,
            opp_obs,
            args.export_html,
            seed=args.seed,
        )
        print(f"Saved HTML replay to {replay_path}")


if __name__ == "__main__":
    main()
