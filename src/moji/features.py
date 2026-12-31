"""Public (34, 889) and privileged Oracle (34, 908) feature extractors for Mahjax observations."""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp

# Import Mahjax at module level so its constants are never created inside a JAX trace.
from mahjax import Action
from mahjax.mahjong_4p.constants import DORA_ARRAY

PUBLIC_CHANNELS = 889
ORACLE_EXTRA_CHANNELS = 19
ORACLE_CHANNELS = PUBLIC_CHANNELS + ORACLE_EXTRA_CHANNELS

_PUBLIC_KEYS = (
    "hand",
    "is_red",
    "last_draw",
    "shanten_count",
    "discard_shanten",
    "can_win",
    "discard_can_win",
    "furiten",
    "is_discard_node",
    "melds",
    "action_history",
    "scores",
    "round",
    "round_limit",
    "honba",
    "kyotaku",
    "prevalent_wind",
    "seat_wind",
    "dora_indicators",
    "ippatsu",
    "riichi",
    "is_hand_concealed",
    "wall_remaining",
    "tiles_seen",
    "target",
    "last_player",
)


def _tile_type(tile: jax.Array) -> jax.Array:
    """Map red-aware tile ids (34, 35, 36 = red fives; -1 = none) to [0..33]."""
    return jnp.where(tile >= 34, 9 * (tile - 34) + 4, tile)


def _one_hot(x: jax.Array, n: int) -> jax.Array:
    return jax.nn.one_hot(x, n, dtype=jnp.float32)


def _at_least(count: jax.Array, n: int) -> jax.Array:
    return (count[..., None] > jnp.arange(n)).astype(jnp.float32)


def _everywhere(*values: jax.Array) -> jax.Array:
    return jnp.tile(jnp.hstack(values), (34, 1))


def _index_per_player(mask: jax.Array, player: jax.Array) -> jax.Array:
    """Number events in `mask` per player as 0, 1, 2, ...; others receive sentinel 999."""
    count = jnp.cumsum(mask[:, None] & (player[:, None] == jnp.arange(4)), axis=0)
    return jnp.where(mask, count[jnp.arange(len(mask)), player] - 1, 999)


def extract_public_features(obs: Mapping[str, jax.Array]) -> jax.Array:
    """Convert one Mahjax observation into a public (34, 889) float32 tensor.

    Reads only explicitly named public/self observation keys so calling this on
    `env.observe_privileged(state)` can never leak opponents' concealed hands.
    """
    pub = {k: obs[k].astype(jnp.int32) for k in _PUBLIC_KEYS}

    # Events of this round, oldest first.
    player, action, tsumogiri = pub["action_history"]
    num_events = (action >= 0).sum()
    age = (num_events - jnp.arange(len(action))) / 128
    tile = _tile_type(action)
    discard = tsumogiri >= 0
    riichi = action == Action.RIICHI
    call = (action >= Action.PON) & (action <= Action.CHI_R_RED)
    self_kan = (action >= 37) & (action <= 70)  # closed or added: 37 + tile type

    # My hand and tile-level visibility / efficiency info.
    draw = _one_hot(_tile_type(pub["last_draw"]), 34)
    after_call = pub["is_discard_node"] * (pub["last_draw"] < 0)
    wait = pub["discard_can_win"] > 0  # [discard, winning tile]
    unseen = 4 - pub["tiles_seen"]
    yakuhai = (
        _one_hot(27 + pub["seat_wind"], 34)
        + _one_hot(27 + pub["prevalent_wind"], 34)
        + (jnp.arange(34) >= 31)
    )
    dora = jnp.zeros(34).at[DORA_ARRAY[_tile_type(pub["dora_indicators"])]].add(pub["dora_indicators"] >= 0)
    in_river = jnp.zeros((34, 4)).at[tile, player].max(discard)
    riichi_before = jnp.cumsum(riichi[:, None] & (player[:, None] == jnp.arange(4)), axis=0) > 0
    after_riichi = jnp.zeros((34, 4)).at[tile].max(discard[:, None] & riichi_before)
    hand = [
        _at_least(pub["hand"], 4),
        pub["is_red"],
        _one_hot(pub["discard_shanten"][:, 0], 9),  # standard hand
        _one_hot(pub["discard_shanten"][:, 1], 14),  # seven pairs
        _one_hot(pub["discard_shanten"][:, 2], 14),  # thirteen orphans
        pub["can_win"] * (1 - after_call),  # guard stale can_win after pon/chi
        wait,
        wait.sum(1) / 13,
        jnp.minimum((wait * unseen).sum(1), 31) / 31,
        draw,
        draw * (pub["last_draw"] >= 34),
        _at_least(yakuhai, 2),
        _at_least(pub["tiles_seen"], 4),
        _at_least(dora, 4),
        in_river,
        after_riichi[:, 1:],  # discarded by anyone after each opponent's riichi
        _everywhere(_one_hot(pub["shanten_count"] + 1, 10), pub["furiten"], pub["is_discard_node"]),
    ]

    # Melds: 10 channels for each of 4 players x 4 melds (160 channels).
    kind, called, source = pub["melds"]
    called_type = jnp.where(kind >= 0, _tile_type(called), -1)
    chi = (kind >= Action.CHI_L) & (kind <= Action.CHI_R_RED)
    pon = (kind == Action.PON) | (kind == Action.PON_RED)
    lowest = called_type - chi * (kind - Action.CHI_L) // 2
    at_called = _one_hot(called_type, 34)
    run = sum(_one_hot(lowest + i, 34) for i in range(3))
    copies = jnp.where(chi[..., None], run, jnp.where(pon, 3, 4)[..., None] * at_called)
    red_from_hand = jnp.isin(
        kind, jnp.array([Action.PON_RED, Action.CHI_L_RED, Action.CHI_M_RED, Action.CHI_R_RED])
    )
    red_five = jnp.where(red_from_hand, called_type // 9 * 9 + 4, -1)
    closed_kan = self_kan & ((kind[player] == action[:, None]) & (source[player] == 0)).any(1)
    made = _index_per_player(call | closed_kan, player)
    meld_age = jnp.zeros((4, 4)).at[player, made].set(age, mode="drop")
    melds = jnp.concatenate(
        [
            _at_least(copies, 4),
            at_called[..., None] * _one_hot(source - 1, 3)[:, :, None],  # right, across, left
            at_called[..., None] * (called >= 34)[:, :, None, None],  # called tile is red five
            _one_hot(red_five, 34)[..., None],  # red five came from hand
            at_called[..., None] * meld_age[:, :, None, None],
        ],
        axis=-1,
    ).transpose(2, 0, 1, 3)

    # Rivers: 6 channels for each of 4 players x 24 discards in order (576 channels).
    event = [discard, action >= 34, tsumogiri == 1, jnp.roll(call, -1), jnp.roll(riichi, 1), age]
    rivers = jnp.zeros((34, 4, 24, 6))
    rivers = rivers.at[tile, player, _index_per_player(discard, player)].set(
        jnp.stack(event, axis=1), mode="drop"
    )

    # Table context (43 channels).
    table = [
        _everywhere(jnp.zeros(4).at[player].add(riichi * age)),
        jnp.zeros((34, 4)).at[action - 37, player].add(self_kan * age, mode="drop"),
        _everywhere(
            pub["riichi"],
            pub["ippatsu"],
            pub["is_hand_concealed"],
            (pub["scores"] + 250) / 1250,
            pub["round"] / 11,
            pub["round_limit"] / 11,
            pub["honba"] / 10,
            pub["kyotaku"] / 10,
            pub["wall_remaining"] / 70,
            _one_hot(pub["prevalent_wind"], 3),
            _one_hot(pub["seat_wind"], 4),
            _one_hot(pub["last_player"] + 1, 5),
        ),
        _one_hot(_tile_type(pub["target"]), 34),
        _everywhere(num_events / 128),
    ]

    return jnp.column_stack(hand + [melds.reshape(34, -1), rivers.reshape(34, -1)] + table).astype(jnp.float32)


def append_oracle_channels(pub_x: jax.Array, priv_obs: Mapping[str, jax.Array]) -> jax.Array:
    """Append 19 critic-only hidden-information channels onto precomputed public features.

    Channels appended to `(34, 889)` -> `(34, 908)`:
      - 12 channels: opponents' concealed hand counts (`>= 1..4` for right/across/left)
      -  3 channels: opponents' concealed red fives (`right/across/left`)
      -  4 channels: exact remaining live-wall copies (`>= 1..4` per tile type)
    """
    others_hand = priv_obs["others_hand"].astype(jnp.int32)  # (3, 34)
    others_hand_planes = _at_least(others_hand.T, 4).reshape(34, 12)
    others_red_planes = priv_obs["others_is_red"].T.astype(jnp.float32)  # (34, 3)
    tiles_seen = priv_obs["tiles_seen"].astype(jnp.int32)  # (34,)
    live_wall = jnp.clip(4 - tiles_seen - others_hand.sum(axis=0), 0, 4)
    live_wall_planes = _at_least(live_wall, 4)  # (34, 4)
    return jnp.concatenate([pub_x, others_hand_planes, others_red_planes, live_wall_planes], axis=1).astype(
        jnp.float32
    )


def extract_oracle_features(priv_obs: Mapping[str, jax.Array]) -> jax.Array:
    """Convert one privileged Mahjax observation into a (34, 908) float32 tensor."""
    return append_oracle_channels(extract_public_features(priv_obs), priv_obs)
