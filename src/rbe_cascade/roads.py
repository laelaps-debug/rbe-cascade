"""Road network connectivity under flooding.

This module exists to compute two indicators that CWA 18284:2026 Annex D
already specifies and gives no computational procedure for:

    B2.4.v2  Alternative Routes for Critical Connections   % LIB
             Length of critical road segments with no alternative route
             during flooding, over the total length of the concerned routes.

    B2.1.v4  Operational Redundancy and Resilience          % HIB
             Share of network length with a viable alternative route, at an
             acceptable extra travel time (the Annex gives under 15 minutes
             as its example).

Both are the same question asked with opposite polarity: with the flooded
segments removed, can traffic still get from one end of a critical
connection to the other, soon enough to count. Answering it needs a graph,
a shortest-path search and a detour tolerance -- none of which Annex D
supplies, which is presumably why these indicators are in practice scored
by expert judgement.

That they are coded `.v` matters. The CWA places a flood-conditioned
topology property in the *vulnerability* term, not in hazard or exposure.
Anything else derived from network structure under a given flood -- a
service-loss probability over a dependency graph, for instance -- is the
same species of indicator and belongs in the same place.

Nothing here depends on a graph library. Dijkstra over a few thousand
segments is a dozen lines, and the dependency is not worth the reader's
installation trouble.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

#: Default speed used to convert a detour length into extra travel time, in
#: km/h. Annex D's example tolerance is expressed in minutes, so a length
#: has to become a duration somewhere; urban arterial speed under flood
#: conditions is well below the posted limit.
DEFAULT_SPEED_KMH = 25.0

#: Annex D B2.1.v4 gives "under 15 minutes" as its example of an acceptable
#: extra travel time. It is an example in the source, not a normative
#: threshold, and it belongs to contextualisation (§5.2.7).
DEFAULT_MAX_EXTRA_MINUTES = 15.0


@dataclass(frozen=True)
class RoadSegment:
    """One stretch of road between two junctions.

    Attributes:
        id: Identifier.
        u, v: Junction identifiers at each end.
        length_m: Centreline length.
        elevation_m: Representative ground height along the segment. Annex D
            B2.4-e2 scores a segment by whether it is at or below the local
            flood elevation benchmark, so one height per segment is the
            granularity the indicator asks for.
        critical: Whether this segment forms part of a "critical connection"
            in the sense of B2.4.v2. Which connections are critical is a
            contextualisation decision (§5.2.4), not a property of the road.
    """

    id: str
    u: str
    v: str
    length_m: float
    elevation_m: float
    critical: bool = False

    def __post_init__(self) -> None:
        if self.length_m <= 0:
            raise ValueError(f"segment {self.id} must have positive length")
        if self.u == self.v:
            raise ValueError(f"segment {self.id} is a loop at {self.u}")


@dataclass
class RoadNetwork:
    """An undirected road graph with per-segment length and elevation."""

    segments: list[RoadSegment]
    _adjacency: dict[str, list[tuple[str, str, float]]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if len({s.id for s in self.segments}) != len(self.segments):
            raise ValueError("segment ids must be unique")
        self._adjacency = {}
        for seg in self.segments:
            self._adjacency.setdefault(seg.u, []).append((seg.v, seg.id, seg.length_m))
            self._adjacency.setdefault(seg.v, []).append((seg.u, seg.id, seg.length_m))

    @property
    def junctions(self) -> list[str]:
        return sorted(self._adjacency)

    @property
    def total_length_m(self) -> float:
        return float(sum(s.length_m for s in self.segments))

    def critical_segments(self) -> list[RoadSegment]:
        return [s for s in self.segments if s.critical]

    def critical_length_m(self) -> float:
        return float(sum(s.length_m for s in self.critical_segments()))

    def flooded(self, flood_level_m: float) -> set[str]:
        """Ids of segments at or below the flood elevation benchmark.

        "At or below" follows Annex D B2.4-e2, which counts a segment as
        affected when its elevation is at or below the benchmark -- so the
        comparison is inclusive, and a segment exactly at the level counts.
        """
        return {s.id for s in self.segments if s.elevation_m <= flood_level_m}

    def shortest_path_length_m(
        self, source: str, target: str, excluded: set[str] | None = None
    ) -> float | None:
        """Dijkstra from `source` to `target`, ignoring `excluded` segments.

        Returns None when no route exists, which is the case B2.4.v2 is
        looking for.
        """
        if source not in self._adjacency or target not in self._adjacency:
            return None
        if source == target:
            return 0.0
        excluded = excluded or set()

        best: dict[str, float] = {source: 0.0}
        queue: list[tuple[float, str]] = [(0.0, source)]
        visited: set[str] = set()

        while queue:
            distance, node = heapq.heappop(queue)
            if node in visited:
                continue
            if node == target:
                return distance
            visited.add(node)
            for neighbour, segment_id, length in self._adjacency.get(node, []):
                if segment_id in excluded or neighbour in visited:
                    continue
                candidate = distance + length
                if candidate < best.get(neighbour, math.inf):
                    best[neighbour] = candidate
                    heapq.heappush(queue, (candidate, neighbour))
        return None


@dataclass
class SegmentVerdict:
    """Whether one critical segment keeps a usable alternative under flood."""

    segment: RoadSegment
    baseline_m: float | None
    detour_m: float | None
    extra_minutes: float | None
    has_alternative: bool
    reason: str


def alternative_route_analysis(
    network: RoadNetwork,
    flood_level_m: float,
    max_extra_minutes: float = DEFAULT_MAX_EXTRA_MINUTES,
    speed_kmh: float = DEFAULT_SPEED_KMH,
) -> list[SegmentVerdict]:
    """Test every critical segment for a surviving alternative route.

    For each critical segment, the question is whether its two ends are still
    connected once every flooded segment -- including the critical one itself
    -- is removed, and whether the surviving route costs less than
    `max_extra_minutes` more than the dry shortest path.

    A critical segment that is not itself flooded still gets tested, because
    flooding elsewhere can sever the route it belongs to. Annex D's wording
    is about the route, not the segment.

    The detour is measured against the dry-network shortest path between the
    same two junctions rather than against the segment's own length, so a
    segment that was already a detour is not penalised twice.
    """
    if speed_kmh <= 0:
        raise ValueError("speed must be positive")
    flooded = network.flooded(flood_level_m)
    metres_per_minute = speed_kmh * 1000.0 / 60.0

    verdicts: list[SegmentVerdict] = []
    for segment in network.critical_segments():
        baseline = network.shortest_path_length_m(
            segment.u, segment.v, excluded=set()
        )
        detour = network.shortest_path_length_m(
            segment.u, segment.v, excluded=flooded | {segment.id}
        )

        if detour is None:
            verdicts.append(
                SegmentVerdict(segment, baseline, None, None, False,
                               "no surviving route between its ends")
            )
            continue

        reference = baseline if baseline is not None else segment.length_m
        extra_minutes = max(0.0, (detour - reference)) / metres_per_minute
        acceptable = extra_minutes <= max_extra_minutes
        verdicts.append(
            SegmentVerdict(
                segment, baseline, detour, extra_minutes, acceptable,
                "within tolerance" if acceptable
                else f"detour costs {extra_minutes:.1f} min",
            )
        )
    return verdicts


def b2_4_v2_no_alternative_share(
    network: RoadNetwork,
    flood_level_m: float,
    max_extra_minutes: float = DEFAULT_MAX_EXTRA_MINUTES,
    speed_kmh: float = DEFAULT_SPEED_KMH,
) -> float:
    """Annex D B2.4.v2, as a percentage. Lower is better.

    Length of critical segments left with no acceptable alternative route,
    over the total critical length. Returns 0.0 when no segment is marked
    critical, since the indicator is then vacuous rather than perfect -- the
    caller should treat an empty critical set as missing data, and
    `annex_d.py` does.
    """
    critical_length = network.critical_length_m()
    if critical_length == 0:
        return 0.0
    failing = sum(
        v.segment.length_m
        for v in alternative_route_analysis(
            network, flood_level_m, max_extra_minutes, speed_kmh
        )
        if not v.has_alternative
    )
    return 100.0 * failing / critical_length


def b2_1_v4_redundancy_share(
    network: RoadNetwork,
    flood_level_m: float,
    max_extra_minutes: float = DEFAULT_MAX_EXTRA_MINUTES,
    speed_kmh: float = DEFAULT_SPEED_KMH,
) -> float:
    """Annex D B2.1.v4, as a percentage. Higher is better.

    The complement of B2.4.v2: share of critical length that keeps a viable
    alternative. Provided separately because the two Annex D indicators have
    opposite directions of performance and normalising the wrong one inverts
    the result.
    """
    return 100.0 - b2_4_v2_no_alternative_share(
        network, flood_level_m, max_extra_minutes, speed_kmh
    )


def b2_4_e1_network_density(network: RoadNetwork, urban_area_km2: float) -> float:
    """Annex D B2.4-e1, in m/km². Lower is better.

    Total road length clipped to the urban boundary over the urban area. The
    clipping is the caller's job: pass a network already restricted to the
    study area, and the area of that same boundary.
    """
    if urban_area_km2 <= 0:
        raise ValueError("urban area must be positive")
    return network.total_length_m / urban_area_km2


def b2_4_e2_low_lying_share(network: RoadNetwork, flood_level_m: float) -> float:
    """Annex D "Elevation of Infrastructure", in %. Lower is better.

    Share of road length at or below the local flood elevation benchmark.

    Annex D gives this indicator the code B2.4-e1, which Table D.2 already
    uses for the network-density indicator above. The duplicate is in the
    published text. It is reported here as B2.4-e2 so that the two can be
    told apart, and the deviation is recorded in `annex_d.DEVIATIONS`.
    """
    total = network.total_length_m
    if total == 0:
        return 0.0
    flooded = network.flooded(flood_level_m)
    low = sum(s.length_m for s in network.segments if s.id in flooded)
    return 100.0 * low / total


def synthetic_grid(
    rows: int = 12,
    cols: int = 12,
    spacing_m: float = 300.0,
    valley_row: float | None = None,
    slope: float = 2.0,
    exponent: float = 1.4,
    seed: int = 20261130,
) -> RoadNetwork:
    """A grid road network over a valley, for tests and the demonstration.

    A grid is the right shape for exercising B2.4.v2: it has redundancy
    everywhere by construction, so the indicator only rises once flooding
    removes enough of it. Elevation falls towards `valley_row`, so flooding
    takes out a contiguous band rather than a scatter.

    Two sets of segments are marked critical, standing in for the designated
    critical connections a real contextualisation would name (§5.2.4): the
    east-west route along the valley floor, which floods first, and a
    north-south route that has to cross the valley, which is severed rather
    than submerged. Those two fail for different reasons, which is the point
    of marking both.

    A north-south segment takes the lower of the two rows it spans, because a
    road is impassable once any part of it is under water.

    One property of the result is worth expecting rather than being surprised
    by: B2.4.v2 does not respond smoothly. It sits at zero while the grid
    still has spare routes, jumps tens of points when the valley severs the
    crossings, then climbs in steps. Redundancy fails in jumps, so the
    indicator does too — and the Risk Value inherits it. Anything built on
    this indicator needs a sensitivity sweep over flood level rather than a
    single scenario.
    """
    rng = np.random.default_rng(seed)
    if valley_row is None:
        valley_row = (rows - 1) / 2.0

    def elevation(r: float) -> float:
        return float(
            30.0 + slope * abs(r - valley_row) ** exponent + rng.normal(0, 0.15)
        )

    segments: list[RoadSegment] = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:  # east-west
                segments.append(
                    RoadSegment(
                        id=f"ew-{r}-{c}", u=f"n{r}-{c}", v=f"n{r}-{c+1}",
                        length_m=spacing_m, elevation_m=elevation(r),
                        critical=(r == int(valley_row)),
                    )
                )
            if r + 1 < rows:  # north-south, spanning two elevations
                segments.append(
                    RoadSegment(
                        id=f"ns-{r}-{c}", u=f"n{r}-{c}", v=f"n{r+1}-{c}",
                        length_m=spacing_m,
                        elevation_m=min(elevation(r), elevation(r + 1)),
                        critical=(c == 0),
                    )
                )
    return RoadNetwork(segments=segments)


def b9_1_v5_travel_time_minutes(
    network: RoadNetwork,
    origins: list[str],
    headquarters: str,
    flood_level_m: float | None = None,
    speed_kmh: float = DEFAULT_SPEED_KMH,
) -> tuple[float | None, list[tuple[str, float | None]]]:
    """Annex D B9.1.v5, "Travel times for aid", in minutes. Lower is better.

    Average travel time between the inhabited centre of the investigated area
    and the civil protection headquarters.

    The Annex gives one line of assessment methodology -- average the travel
    times -- and does not say under what network conditions. That omission
    matters more here than anywhere else in Table D.2, because this indicator
    sits in a flood Key Risk Category and describes getting help to people
    during a flood. Computed on the dry network it is a property of the road
    layout and barely moves. Computed with flooded segments removed it is the
    thing the criterion is plainly about, and it can be unbounded, because an
    origin can be cut off entirely.

    Both are offered: pass `flood_level_m=None` for the dry network, or a
    level for the flooded one. An origin with no surviving route returns None
    for itself and makes the average None, because an unreachable district
    does not have a long travel time, it has no travel time, and averaging it
    away as a large number would hide exactly the case the indicator exists
    to catch.

    Returns:
        (average minutes or None, per-origin [(origin, minutes or None)]).
    """
    if speed_kmh <= 0:
        raise ValueError("speed must be positive")
    if not origins:
        raise ValueError("at least one inhabited centre is required")
    metres_per_minute = speed_kmh * 1000.0 / 60.0
    excluded = network.flooded(flood_level_m) if flood_level_m is not None else set()

    per_origin: list[tuple[str, float | None]] = []
    for origin in origins:
        distance = network.shortest_path_length_m(origin, headquarters, excluded)
        per_origin.append(
            (origin, None if distance is None else distance / metres_per_minute)
        )

    times = [t for _, t in per_origin]
    if any(t is None for t in times):
        return None, per_origin
    return float(sum(times) / len(times)), per_origin
