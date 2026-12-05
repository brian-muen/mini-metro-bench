"""Weekly upgrade offers (GM-10b / D-042).

At each GM-10a week boundary the interactive game presents a small SET of upgrade
offers. This module owns the OFFER DATA MODEL and a PURE, deterministic generator;
it deliberately imports only the standard library (no pygame/mediator/entity/config)
so it stays import-safe on every headless/RL path with no import cycle.

GM-10b generates offers only; APPLYING a chosen offer is GM-10c, the per-kind
effects are GM-10d-g, and replay/persistence reconciliation is GM-10h. The offer
RNG is supplied by the caller (the mediator derives a per-week `random.Random`
read-only from the already-persisted gameplay RNG state, so offers are
Continue-exact without any new persisted state); this module never seeds itself.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum


class OfferKind(Enum):
    """The kinds of upgrade a week boundary can offer (effects land in GM-10d-g)."""

    NEW_LINE = "new_line"
    LOCOMOTIVE = "locomotive"
    CARRIAGE = "carriage"
    TUNNEL = "tunnel"
    # Banked into Mediator.interchange_inventory; a separate place_interchange action
    # puts it on a station. Offered only where a placement channel exists.
    INTERCHANGE = "interchange"


_KIND_LABELS: dict[OfferKind, str] = {
    OfferKind.NEW_LINE: "New Line",
    OfferKind.LOCOMOTIVE: "+1 Locomotive",
    OfferKind.CARRIAGE: "+1 Carriage",
    OfferKind.TUNNEL: "+1 Tunnel",
    OfferKind.INTERCHANGE: "Interchange",
}


@dataclass(frozen=True)
class Offer:
    """One immutable upgrade offer: its kind and the human label to display."""

    kind: OfferKind
    label: str


def describe(kind: OfferKind, *, tunnel_grant: int = 1) -> Offer:
    """The canonical Offer for a kind (its fixed display label).

    ``tunnel_grant`` is how many tunnels a Tunnel offer gives (a ruleset sets it; the
    label says so, e.g. "+2 Tunnels").
    """

    if kind is OfferKind.TUNNEL and tunnel_grant != 1:
        return Offer(kind=kind, label=f"+{tunnel_grant} Tunnels")
    return Offer(kind=kind, label=_KIND_LABELS[kind])


# EXPLICITLY-ORDERED candidate pools so `random.sample` draws deterministically for
# a given RNG state. TUNNEL is offered only on a map with a finite tunnel budget
# (a bounded map); on the open CLASSIC map (unbounded, `num_tunnels is None`) a
# tunnel grant is meaningless, so it is excluded.
_BOUNDED_POOL: tuple[OfferKind, ...] = (
    OfferKind.NEW_LINE,
    OfferKind.LOCOMOTIVE,
    OfferKind.CARRIAGE,
    OfferKind.TUNNEL,
)
_CLASSIC_POOL: tuple[OfferKind, ...] = (
    OfferKind.NEW_LINE,
    OfferKind.LOCOMOTIVE,
    OfferKind.CARRIAGE,
)


def generate_offers(
    rng: random.Random,
    *,
    count: int,
    tunnels_bounded: bool,
    interchange_available: bool = False,
    locomotive_offered: bool = True,
    new_line_offered: bool = True,
    tunnel_grant: int = 1,
    weights: tuple[tuple[str, float], ...] | None = None,
    forced_tunnel_chance: float | None = None,
) -> tuple[Offer, ...]:
    """Draw ``count`` DISTINCT upgrade offers from the map-appropriate pool.

    Pure and deterministic: the ONLY randomness consumer is ``rng`` (the caller
    owns seeding). ``tunnels_bounded`` selects the pool -- the four kinds on a
    finite-tunnel map, the three non-tunnel kinds on an unbounded (CLASSIC) map.
    ``interchange_available`` appends INTERCHANGE as one more pool entry (equally likely
    unless ``weights`` says otherwise)
    (the existing uniform pool rule, still provisional); the caller sets it only when the
    game has a way to place an Interchange and a station left to take one. When False the
    pool -- and so every seeded draw -- is exactly what it was before INTERCHANGE existed.

    The last three keywords are for rulesets that change the weekly economy
    (``mm-current-2``); their defaults are the legacy pool. ``locomotive_offered=False``
    drops the locomotive (it is granted every week instead), ``new_line_offered=False``
    drops New Line (the line cap is reached), and ``tunnel_grant`` sizes the Tunnel offer.
    ``weights`` ((kind value, weight) pairs; ``mm-current-3``) makes the draw weighted
    without replacement instead of uniform; None keeps every seeded draw unchanged.
    ``forced_tunnel_chance`` (``mm-current-11``) first draws once and, below that
    chance, offers a Tunnel before the rest are drawn; None draws nothing extra.
    """

    if count < 1:
        raise ValueError(f"count must be a positive number of offers, got {count!r}")
    pool = _BOUNDED_POOL if tunnels_bounded else _CLASSIC_POOL
    if interchange_available:
        pool = (*pool, OfferKind.INTERCHANGE)
    pool = tuple(
        kind
        for kind in pool
        if (locomotive_offered or kind is not OfferKind.LOCOMOTIVE)
        and (new_line_offered or kind is not OfferKind.NEW_LINE)
    )
    # `sample` gives DISTINCT kinds (never "+1 Locomotive" twice). The min() clamps
    # a count larger than the pool -- a SILENT cap: harmless at OFFERS_PER_WEEK=2
    # over the 3-kind CLASSIC pool, but a future count > pool would yield fewer
    # offers on CLASSIC. Fine for now; revisit if OFFERS_PER_WEEK grows past 3.
    forced: list[OfferKind] = []
    if forced_tunnel_chance is not None and OfferKind.TUNNEL in pool:
        if rng.random() < forced_tunnel_chance:
            forced = [OfferKind.TUNNEL]
            pool = tuple(kind for kind in pool if kind is not OfferKind.TUNNEL)
    left = min(count - len(forced), len(pool))
    if weights is None:
        drawn = forced + rng.sample(pool, left)
    else:
        drawn = forced + _weighted_sample(rng, pool, dict(weights), left)
    return tuple(describe(kind, tunnel_grant=tunnel_grant) for kind in drawn)


def _weighted_sample(
    rng: random.Random, pool: tuple[OfferKind, ...], weights: dict, count: int
) -> list[OfferKind]:
    """Draw ``count`` distinct kinds, each draw weighted among those still left."""

    missing = [kind.value for kind in pool if kind.value not in weights]
    if missing:
        raise ValueError(
            f"offer weights {weights} give no weight for {missing}; weight every kind "
            "the pool can offer"
        )
    for kind in pool:
        weight = weights[kind.value]
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not 0 < weight < float("inf")
        ):
            raise ValueError(
                f"offer weight for {kind.value!r} is {weight!r}; give a positive "
                "finite number (leave a kind out of the pool instead of weighting it 0)"
            )
    left = list(pool)
    drawn = []
    for _ in range(count):
        kind = rng.choices(left, weights=[weights[k.value] for k in left])[0]
        drawn.append(kind)
        left.remove(kind)
    return drawn
