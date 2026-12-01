"""Will the cascade activate? Answered before the expensive part runs.

The propagation only does something when an asset with dependents below it is
submerged. With inferred cabinets that reduces to one comparison: the lowest
cabinet's ground height against the flood level. Both sides are known as soon
as assets and elevations are in hand, which is long before any model runs.

So this module answers the question up front, and more usefully, says which
knob to turn when the answer is no. Everything here is pure arithmetic over
data already fetched -- no network, no model -- so a slider can be wired
straight to it and the verdict updates as it moves.

The measurement behind it is in docs/ACTIVATION_PLAN.md: the controlling
variable is the NUMBER of cabinets, because `infer_cabinets` sorts along a
space-filling curve and more groups push the lowest group-centroid further
down the elevation distribution. Density and study-area size do not enter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import Asset
from .paris import infer_cabinets

#: Group sizes offered as a lever, smallest first. The Ville de Paris lighting
#: CCTP gives about 20 points per coffret and 60 per armoire; below about 10
#: the object stops resembling either.
CANDIDATE_GROUP_SIZES: tuple[int, ...] = (10, 15, 20, 30, 40, 60)

#: Below this many street assets there are too few groups for the lowest
#: cabinet to land anywhere near the bottom of the distribution, whatever the
#: group size.
MIN_USEFUL_ASSETS = 150


@dataclass
class Verdict:
    """Whether a configuration can activate, and what to do if not."""

    n_assets: int
    n_cabinets: int
    group_size: int
    lowest_cabinet_m: float | None
    lowest_cabinet_percentile: float | None
    flood_level_m: float
    flood_share: float
    activates: bool
    headroom_m: float | None
    reason: str
    levers: list[str] = field(default_factory=list)

    @property
    def margin_points(self) -> float | None:
        """Percentile gap between the flood and the lowest cabinet.

        Positive means the flood reaches past the lowest cabinet, with that
        much slack. It is the number to watch while moving a slider: a
        configuration that activates on a margin of half a point will stop
        activating on the next study area.
        """
        if self.lowest_cabinet_percentile is None:
            return None
        return self.flood_share * 100.0 - self.lowest_cabinet_percentile

    def as_dict(self) -> dict:
        return {
            "n_assets": self.n_assets,
            "n_cabinets": self.n_cabinets,
            "group_size": self.group_size,
            "lowest_cabinet_m": self.lowest_cabinet_m,
            "lowest_cabinet_percentile": self.lowest_cabinet_percentile,
            "flood_level_m": self.flood_level_m,
            "flood_share_pct": self.flood_share * 100.0,
            "activates": self.activates,
            "headroom_m": self.headroom_m,
            "margin_points": self.margin_points,
            "reason": self.reason,
            "levers": self.levers,
        }


def cabinet_elevations(
    assets: list[Asset], group_size: int, lon_scale: float = 1.0
) -> np.ndarray:
    """Ground heights the inferred cabinets would sit at, for this grouping.

    The cabinets are placed at group centroids and given the median elevation
    of their members. That median is biased high -- it is why the first real
    Paris run was inert -- so this is a conservative estimate of where the
    real sampled ground height would be, and a configuration that activates
    on this basis will usually still activate once each centroid's own
    elevation is looked up.
    """
    if not assets:
        return np.array([])
    cabinets, _ = infer_cabinets(
        assets, lamps_per_cabinet=group_size, lon_scale=lon_scale
    )
    return np.array([c.elevation for c in cabinets], dtype=float)


def assess(
    assets: list[Asset],
    flood_level_m: float,
    group_size: int = 20,
    lon_scale: float = 1.0,
    search_levers: bool = True,
) -> Verdict:
    """Decide whether this configuration can activate, and why.

    Args:
        assets: Street assets carrying real elevations.
        flood_level_m: Water surface in the same datum as the elevations.
        group_size: Assets per inferred cabinet.
        lon_scale: cos(latitude) when positions are in degrees, 1.0 in metres.
        search_levers: Try other group sizes and report which would work.
            Costs one grouping pass per candidate, still milliseconds.
    """
    z = np.array([a.elevation for a in assets], dtype=float)
    n = len(assets)

    if n == 0:
        return Verdict(
            n_assets=0, n_cabinets=0, group_size=group_size,
            lowest_cabinet_m=None, lowest_cabinet_percentile=None,
            flood_level_m=flood_level_m, flood_share=0.0, activates=False,
            headroom_m=None,
            reason="no assets. Fetch a study area first.",
            levers=["Pick a study area and fetch its assets."],
        )

    flood_share = float((z <= flood_level_m).mean())
    cabinets = cabinet_elevations(assets, group_size, lon_scale)

    if cabinets.size == 0:
        return Verdict(
            n_assets=n, n_cabinets=0, group_size=group_size,
            lowest_cabinet_m=None, lowest_cabinet_percentile=None,
            flood_level_m=flood_level_m, flood_share=flood_share,
            activates=False, headroom_m=None,
            reason="grouping produced no cabinets.",
            levers=[f"Reduce group size below {group_size}."],
        )

    lowest = float(cabinets.min())
    percentile = float((z < lowest).mean() * 100.0)
    activates = lowest <= flood_level_m
    headroom = flood_level_m - lowest

    if activates:
        reason = (
            f"the lowest of {cabinets.size} cabinets sits at {lowest:.2f} m, "
            f"{headroom:.2f} m below the flood level, so it floods and "
            f"propagates to everything it feeds."
        )
    else:
        reason = (
            f"the lowest of {cabinets.size} cabinets sits at {lowest:.2f} m, "
            f"{-headroom:.2f} m ABOVE the flood level at "
            f"{flood_level_m:.2f} m. No cabinet floods, so nothing "
            f"propagates and every cascade figure will equal the published "
            f"method. That is not a finding about dependency."
        )

    verdict = Verdict(
        n_assets=n, n_cabinets=int(cabinets.size), group_size=group_size,
        lowest_cabinet_m=lowest, lowest_cabinet_percentile=percentile,
        flood_level_m=flood_level_m, flood_share=flood_share,
        activates=activates, headroom_m=headroom, reason=reason,
    )
    if search_levers and not activates:
        verdict.levers = suggest_levers(assets, flood_level_m, group_size, lon_scale)
    return verdict


def suggest_levers(
    assets: list[Asset],
    flood_level_m: float,
    current_group_size: int,
    lon_scale: float = 1.0,
) -> list[str]:
    """Concrete changes that would make this configuration activate.

    Searched rather than guessed: each candidate group size is actually
    grouped and tested. The flood suggestion reports the level that would be
    needed, and says plainly that reaching it by raising rainfall is a choice
    about the scenario rather than a fix to the configuration.
    """
    out: list[str] = []
    z = np.array([a.elevation for a in assets], dtype=float)

    for size in CANDIDATE_GROUP_SIZES:
        if size >= current_group_size:
            continue
        cabinets = cabinet_elevations(assets, size, lon_scale)
        if cabinets.size and float(cabinets.min()) <= flood_level_m:
            pct = float((z < cabinets.min()).mean() * 100.0)
            out.append(
                f"Group at {size} instead of {current_group_size}: "
                f"{cabinets.size} cabinets, lowest at {pct:.1f}% of the "
                f"elevation distribution. Activates."
            )
            break

    if len(assets) < MIN_USEFUL_ASSETS:
        out.append(
            f"Only {len(assets)} assets. Fetch the whole study area rather "
            f"than a capped sample: asset count drives cabinet count, which "
            f"is what decides activation."
        )

    smallest = cabinet_elevations(
        assets, min(CANDIDATE_GROUP_SIZES), lon_scale
    )
    if smallest.size and float(smallest.min()) > flood_level_m:
        needed = float(smallest.min())
        out.append(
            f"No group size reaches the water here. The lowest achievable "
            f"cabinet is at {needed:.2f} m, so this area needs a flood level "
            f"of at least {needed:.2f} m ({needed - flood_level_m:+.2f} m). "
            f"Move to a lower-lying study area; raising rainfall until it "
            f"floods changes the scenario, not the configuration, and the "
            f"run should be labelled as tuned if you do."
        )

    out.append(
        "Or accept it: plant sitting above the flood is a finding about this "
        "area, provided the mechanism is known to work elsewhere."
    )
    return out


def flood_level_for_share(assets: list[Asset], share: float) -> float:
    """The water level that would wet a given share of assets.

    Lets a UI offer "flood 15% of assets" instead of "water at 31.4 m", which
    is the question someone choosing a scenario actually has.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"share must lie in [0, 1], got {share}")
    if not assets:
        raise ValueError("no assets")
    z = np.array([a.elevation for a in assets], dtype=float)
    return float(np.percentile(z, share * 100.0))


def terrain_summary(assets: list[Asset]) -> dict:
    """Elevation statistics, and whether the terrain can grade a flood.

    A study area with no relief floods all at once or not at all under a
    planar fill, so it is unusable however low-lying it is. The thresholds
    are the ones in docs/ACTIVATION_PLAN.md step A1.
    """
    if not assets:
        return {"n": 0, "usable": False,
                "reason": "no assets"}
    z = np.array([a.elevation for a in assets], dtype=float)
    p15, p25, p50, p75 = (float(v) for v in np.percentile(z, [15, 25, 50, 75]))
    spread = p75 - p25
    drop = p50 - p15
    usable = spread >= 3.0 and drop >= 1.5
    return {
        "n": len(assets),
        "min": float(z.min()), "p15": p15, "median": p50, "p75": p75,
        "max": float(z.max()),
        "iqr_spread": spread, "median_minus_p15": drop,
        "usable": usable,
        "reason": (
            "terrain has enough relief to grade a flood"
            if usable else
            f"too flat: IQR spread {spread:.2f} m (need 3.0) and "
            f"{drop:.2f} m drop to p15 (need 1.5). A planar fill over flat "
            f"ground floods everything at once or nothing at all."
        ),
    }
