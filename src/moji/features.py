"""Public (34, 889) and privileged Oracle (34, 19) / (34, 908) feature extractors."""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

# Import Mahjax at module level so its constants are never created inside a JAX trace.
from mahjax import Action
from mahjax.mahjong_4p.constants import DORA_ARRAY

PUBLIC_CHANNELS = 889
COMPACT_PUBLIC_CHANNELS = 313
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


def _one_hot(x: jax.Array, n: int, dtype: DTypeLike = jnp.float32) -> jax.Array:
    return jax.nn.one_hot(x, n, dtype=dtype)


def _at_least(count: jax.Array, n: int, dtype: DTypeLike = jnp.float32) -> jax.Array:
    return (count[..., None] > jnp.arange(n)).astype(dtype)


def _everywhere(*values: jax.Array) -> jax.Array:
    return jnp.tile(jnp.hstack(values), (34, 1))


def _index_per_player(mask: jax.Array, player: jax.Array) -> jax.Array:
    """Number events in `mask` per player as 0, 1, 2, ...; others receive sentinel 999."""
    count = jnp.cumsum(mask[:, None] & (player[:, None] == jnp.arange(4)), axis=0)
    return jnp.where(mask, count[jnp.arange(len(mask)), player] - 1, 999)


def _extract_hand_melds_table(
    pub: dict[str, jax.Array],
    dtype: DTypeLike,
) -> tuple[list[jax.Array], jax.Array, list[jax.Array], tuple[jax.Array, ...]]:
    """Shared public feature builder returning (hand, melds_flat, table, river_inputs)."""
    # Events of this round, oldest first.
    player, action, tsumogiri = pub["action_history"]
    num_events = (action >= 0).sum()
    age = ((num_events - jnp.arange(len(action))) / 128).astype(dtype)
    tile = _tile_type(action)
    discard = tsumogiri >= 0
    riichi = action == Action.RIICHI
    call = (action >= Action.PON) & (action <= Action.CHI_R_RED)
    self_kan = (action >= 37) & (action <= 70)  # closed or added: 37 + tile type

    # My hand and tile-level visibility / efficiency info (110 channels).
    draw = _one_hot(_tile_type(pub["last_draw"]), 34, dtype=dtype)
    after_call = pub["is_discard_node"] * (pub["last_draw"] < 0)
    wait = pub["discard_can_win"] > 0  # [discard, winning tile]
    unseen = 4 - pub["tiles_seen"]
    yakuhai = (
        _one_hot(27 + pub["seat_wind"], 34, dtype=jnp.int32)
        + _one_hot(27 + pub["prevalent_wind"], 34, dtype=jnp.int32)
        + (jnp.arange(34) >= 31).astype(jnp.int32)
    )
    dora = (
        jnp.zeros(34, dtype=jnp.int32)
        .at[DORA_ARRAY[_tile_type(pub["dora_indicators"])]]
        .add((pub["dora_indicators"] >= 0).astype(jnp.int32))
    )
    in_river = jnp.zeros((34, 4), dtype=dtype).at[tile, player].max(discard.astype(dtype))
    riichi_before = jnp.cumsum(riichi[:, None] & (player[:, None] == jnp.arange(4)), axis=0) > 0
    after_riichi = jnp.zeros((34, 4), dtype=dtype).at[tile].max((discard[:, None] & riichi_before).astype(dtype))
    hand = [
        _at_least(pub["hand"], 4, dtype=dtype),
        pub["is_red"].astype(dtype),
        _one_hot(pub["discard_shanten"][:, 0], 9, dtype=dtype),  # standard hand
        _one_hot(pub["discard_shanten"][:, 1], 14, dtype=dtype),  # seven pairs
        _one_hot(pub["discard_shanten"][:, 2], 14, dtype=dtype),  # thirteen orphans
        (pub["can_win"] * (1 - after_call)).astype(dtype),  # guard stale can_win after pon/chi
        wait.astype(dtype),
        (wait.sum(1) / 13).astype(dtype),
        (jnp.minimum((wait * unseen).sum(1), 31) / 31).astype(dtype),
        draw,
        draw * (pub["last_draw"] >= 34).astype(dtype),
        _at_least(yakuhai, 2, dtype=dtype),
        _at_least(pub["tiles_seen"], 4, dtype=dtype),
        _at_least(dora, 4, dtype=dtype),
        in_river,
        after_riichi[:, 1:],  # discarded by anyone after each opponent's riichi
        _everywhere(
            _one_hot(pub["shanten_count"] + 1, 10, dtype=dtype),
            pub["furiten"].astype(dtype),
            pub["is_discard_node"].astype(dtype),
        ),
    ]

    # Melds: 10 channels for each of 4 players x 4 melds (160 channels).
    kind, called, source = pub["melds"]
    called_type = jnp.where(kind >= 0, _tile_type(called), -1)
    chi = (kind >= Action.CHI_L) & (kind <= Action.CHI_R_RED)
    pon = (kind == Action.PON) | (kind == Action.PON_RED)
    lowest = called_type - chi * (kind - Action.CHI_L) // 2
    at_called = _one_hot(called_type, 34, dtype=dtype)
    run = sum(_one_hot(lowest + i, 34, dtype=dtype) for i in range(3))
    copies = jnp.where(chi[..., None], run, jnp.where(pon, 3, 4)[..., None] * at_called)
    red_from_hand = jnp.isin(
        kind, jnp.array([Action.PON_RED, Action.CHI_L_RED, Action.CHI_M_RED, Action.CHI_R_RED])
    )
    red_five = jnp.where(red_from_hand, called_type // 9 * 9 + 4, -1)
    closed_kan = self_kan & ((kind[player] == action[:, None]) & (source[player] == 0)).any(1)
    made = _index_per_player(call | closed_kan, player)
    meld_age = jnp.zeros((4, 4), dtype=dtype).at[player, made].set(age, mode="drop")
    melds = jnp.concatenate(
        [
            _at_least(copies, 4, dtype=dtype),
            at_called[..., None] * _one_hot(source - 1, 3, dtype=dtype)[:, :, None],  # right, across, left
            at_called[..., None] * (called >= 34).astype(dtype)[:, :, None, None],  # called tile is red five
            _one_hot(red_five, 34, dtype=dtype)[..., None],  # red five came from hand
            at_called[..., None] * meld_age[:, :, None, None],
        ],
        axis=-1,
    ).transpose(2, 0, 1, 3)

    # Table context (43 channels).
    table = [
        _everywhere(jnp.zeros(4, dtype=dtype).at[player].add(riichi.astype(dtype) * age)),
        jnp.zeros((34, 4), dtype=dtype).at[action - 37, player].add(self_kan.astype(dtype) * age, mode="drop"),
        _everywhere(
            pub["riichi"].astype(dtype),
            pub["ippatsu"].astype(dtype),
            pub["is_hand_concealed"].astype(dtype),
            ((pub["scores"] + 250) / 1250).astype(dtype),
            (pub["round"] / 11).astype(dtype),
            (pub["round_limit"] / 11).astype(dtype),
            (pub["honba"] / 10).astype(dtype),
            (pub["kyotaku"] / 10).astype(dtype),
            (pub["wall_remaining"] / 70).astype(dtype),
            _one_hot(pub["prevalent_wind"], 3, dtype=dtype),
            _one_hot(pub["seat_wind"], 4, dtype=dtype),
            _one_hot(pub["last_player"] + 1, 5, dtype=dtype),
        ),
        _one_hot(_tile_type(pub["target"]), 34, dtype=dtype),
        _everywhere((num_events / 128).astype(dtype)),
    ]
    river_inputs = (tile, player, action, tsumogiri, discard, call, riichi, age)
    return hand, melds.reshape(34, -1), table, river_inputs


def extract_compact_public_features(obs: Mapping[str, jax.Array], dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Convert one Mahjax observation into a compact (34, 313) non-river public tensor in `dtype`.

    Omits the 576 sparse 3D river scatter planes (replaced by sequential encoders in
    Route 1 Transformer and Route 2 Gated DeltaNet) while retaining hand/shanten/waits,
    genbutsu/post-riichi flags, melds, and table context with strict zero leakage.
    """
    pub = {k: obs[k].astype(jnp.int32) for k in _PUBLIC_KEYS}
    hand, melds_flat, table, _ = _extract_hand_melds_table(pub, dtype)
    return jnp.column_stack(hand + [melds_flat] + table).astype(dtype)


def extract_round_header(obs: Mapping[str, jax.Array]) -> jax.Array:
    """Extract strictly round-invariant table-global header scalars of shape `(6,)` int32.

    Entries: `[round, round_limit, honba, prevalent_wind, dora0_raw_p1, dora0_type_p1]`.
    All entries are identical across all 4 seats and constant from event 0 to round end.
    """
    dora0 = obs["dora_indicators"][0].astype(jnp.int32)
    dora0_raw_p1 = jnp.clip(dora0 + 1, 0, 37)
    dora0_type_p1 = jnp.where(dora0 >= 0, DORA_ARRAY[_tile_type(dora0)].astype(jnp.int32) + 1, jnp.int32(0))
    return jnp.stack(
        [
            obs["round"].astype(jnp.int32),
            obs["round_limit"].astype(jnp.int32),
            obs["honba"].astype(jnp.int32),
            obs["prevalent_wind"].astype(jnp.int32),
            dora0_raw_p1,
            dora0_type_p1,
        ]
    )


def extract_public_features(obs: Mapping[str, jax.Array], dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Convert one Mahjax observation into a public (34, 889) tensor in `dtype`.

    Reads only explicitly named public/self observation keys so calling this on
    `env.observe_privileged(state)` can never leak opponents' concealed hands.
    """
    pub = {k: obs[k].astype(jnp.int32) for k in _PUBLIC_KEYS}
    hand, melds_flat, table, river_inputs = _extract_hand_melds_table(pub, dtype)
    tile, player, action, tsumogiri, discard, call, riichi, age = river_inputs

    # Rivers: 6 channels for each of 4 players x 24 discards in order (576 channels).
    event = [
        discard.astype(dtype),
        (action >= 34).astype(dtype),
        (tsumogiri == 1).astype(dtype),
        jnp.roll(call, -1).astype(dtype),
        jnp.roll(riichi, 1).astype(dtype),
        age,
    ]
    rivers = jnp.zeros((34, 4, 24, 6), dtype=dtype)
    rivers = rivers.at[tile, player, _index_per_player(discard, player)].set(
        jnp.stack(event, axis=1), mode="drop"
    )

    return jnp.column_stack(hand + [melds_flat, rivers.reshape(34, -1)] + table).astype(dtype)


def extract_oracle_extra(priv_obs: Mapping[str, jax.Array], dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Return ONLY the 19 critic-only hidden-information channels as `(34, 19)` in `dtype`.

      - 12 channels: opponents' concealed hand counts (`>= 1..4` for right/across/left)
      -  3 channels: opponents' concealed red fives (`right/across/left`)
      -  4 channels: exact remaining live-wall copies (`>= 1..4` per tile type)
    """
    others_hand = priv_obs["others_hand"].astype(jnp.int32)  # (3, 34)
    others_hand_planes = _at_least(others_hand.T, 4, dtype=dtype).reshape(34, 12)
    others_red_planes = priv_obs["others_is_red"].T.astype(dtype)  # (34, 3)
    tiles_seen = priv_obs["tiles_seen"].astype(jnp.int32)  # (34,)
    live_wall = jnp.clip(4 - tiles_seen - others_hand.sum(axis=0), 0, 4)
    live_wall_planes = _at_least(live_wall, 4, dtype=dtype)  # (34, 4)
    return jnp.concatenate([others_hand_planes, others_red_planes, live_wall_planes], axis=1).astype(dtype)


def append_oracle_channels(
    pub_x: jax.Array,
    priv_obs: Mapping[str, jax.Array],
    dtype: DTypeLike = jnp.float32,
) -> jax.Array:
    """Concatenate the 19 privileged channels onto precomputed `(34, 889)` public features."""
    extra = extract_oracle_extra(priv_obs, dtype=dtype)
    return jnp.concatenate([pub_x.astype(dtype), extra], axis=1).astype(dtype)


def extract_oracle_features(priv_obs: Mapping[str, jax.Array], dtype: DTypeLike = jnp.float32) -> jax.Array:
    """Convert one privileged Mahjax observation into a `(34, 908)` tensor in `dtype`."""
    return append_oracle_channels(extract_public_features(priv_obs, dtype=dtype), priv_obs, dtype=dtype)
