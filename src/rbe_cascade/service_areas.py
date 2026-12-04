"""Cabinet service areas by Voronoi assignment.

Paris withholds COD_ARMOIRE, so which lamp sits on which cabinet has to be
reconstructed. `paris.infer_cabinets` does it by sorting the assets along a
Hilbert curve and cutting the ordering into fixed-length runs. That gets the
*scale* of a cabinet's reach about right -- runs of 60, from the Ville de
Paris CCTP figure -- but it has a defect that is easy to miss: a run is
contiguous along a one-dimensional curve, not in the plane. Wherever the
curve folds, a run straddles the fold, and lamps end up assigned to a cabinet
that is not the nearest one. Nothing in the output says so.

Hahmann and Kedrowski (COSIT 2024, doi:10.4230/LIPIcs.COSIT.2024.21) model
utility service areas as Voronoi polygons around the supplying asset, which
is also what a distribution planner approximates when siting cabinets: feed
each point from the nearest source, because cable costs money. This module
does that.

Two stages, and they are worth keeping apart because only the first is a
guess:

1. **Seeds** -- where the cabinets are. Published, where a city publishes
   them (see `cities.PUBLISHED_CABINET_SOURCES`); otherwise inferred by
   k-means over the lamp positions, which places k sources so as to minimise
   the distance each lamp sits from its source.
2. **Assignment** -- which lamps each seed feeds. Every lamp goes to its
   nearest seed. For a Euclidean metric that *is* the Voronoi partition, so
   the polygons are never needed to compute it; they are only needed to draw
   it.

With published seeds this is a genuine reconstruction and confidence rises
accordingly. With inferred seeds it remains a guess -- a better-shaped guess
than the Hilbert runs, and `compare_assignments` measures by how much rather
than asserting it.

What it does not model: a cabinet has finite capacity, and a pure Voronoi
partition does not respect that. One seed in a dense quarter can collect
several hundred lamps. `capacity_report` returns the distribution so an
over-subscribed cell is visible instead of implied.
"""

from __future__ import annotations

import logging

import numpy as np

from .network import ELECTRIC, Asset, Dependency

log = logging.getLogger(__name__)

#: Confidence on an edge whose seed was inferred rather than published. Same
#: value as the Hilbert path: the assignment rule is better founded, but the
#: seed is still invented, and the seed is what the edge depends on.
INFERRED_SEED_CONFIDENCE = 0.45

#: Confidence on an edge whose seed came from a published cabinet layer. Not
#: 1.0: the cabinet is real and located, but nearest-source assignment is
#: still a model of the cabling, not the cabling.
PUBLISHED_SEED_CONFIDENCE = 0.75


def kmeans_seeds(
    points: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Place k sources to minimise how far each point sits from its source.

    Lloyd's algorithm from a k-means++ start. Implemented here in numpy
    rather than taken from scipy or scikit-learn so that the package keeps
    its four dependencies and still runs from a clean clone.

    Args:
        points: (n, 2) array of positions, in one consistent metric.
        k: number of sources.

    Returns:
        (k, 2) array of source positions.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"points must be (n, 2), got {points.shape}")
    n = len(points)
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if k >= n:
        return points.copy()

    rng = np.random.default_rng(seed)

    # k-means++ seeding: spread the initial sources out, so Lloyd's does not
    # converge onto a degenerate split of one dense cluster.
    centres = np.empty((k, 2))
    centres[0] = points[rng.integers(n)]
    closest = np.sum((points - centres[0]) ** 2, axis=1)
    for i in range(1, k):
        total = closest.sum()
        if total <= 0:
            centres[i] = points[rng.integers(n)]
        else:
            centres[i] = points[rng.choice(n, p=closest / total)]
        closest = np.minimum(
            closest, np.sum((points - centres[i]) ** 2, axis=1)
        )

    for _ in range(max_iter):
        labels = nearest_seed(points, centres)
        moved = 0.0
        for i in range(k):
            members = points[labels == i]
            if len(members) == 0:
                # An empty cell would stay empty forever. Reseed it on the
                # point currently worst served, which is where another
                # source is most wanted.
                worst = int(
                    np.argmax(np.sum((points - centres[labels]) ** 2, axis=1))
                )
                new = points[worst]
            else:
                new = members.mean(axis=0)
            moved = max(moved, float(np.hypot(*(new - centres[i]))))
            centres[i] = new
        if moved < tol:
            break
    return centres


def nearest_seed(points: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Index of the nearest seed for each point: the Voronoi assignment.

    Chunked so that a large study area does not allocate an (n, k) distance
    matrix in one go.
    """
    points = np.asarray(points, dtype=float)
    seeds = np.asarray(seeds, dtype=float)
    if len(seeds) == 0:
        raise ValueError("no seeds")
    out = np.empty(len(points), dtype=int)
    chunk = max(1, int(2_000_000 / max(len(seeds), 1)))
    for start in range(0, len(points), chunk):
        block = points[start : start + chunk]
        d2 = np.sum((block[:, None, :] - seeds[None, :, :]) ** 2, axis=2)
        out[start : start + chunk] = np.argmin(d2, axis=1)
    return out


def build_service_areas(
    street_assets: list[Asset],
    *,
    seeds: np.ndarray | None = None,
    lamps_per_cabinet: int = 60,
    lon_scale: float = 1.0,
    confidence: float | None = None,
    defer_elevation: bool = True,
    seed: int = 0,
) -> tuple[list[Asset], list[Dependency], dict]:
    """Cabinets and their service areas, by nearest-source assignment.

    Args:
        street_assets: the lamps and signals to be fed.
        seeds: (k, 2) published cabinet positions in the same coordinates as
            the assets. None infers them by k-means, which is the Paris case.
        lamps_per_cabinet: used only to choose k when seeds are inferred.
        lon_scale: multiplier on x for coordinates in degrees -- pass
            cos(latitude), or 1.0 for metres. A degree of longitude is about
            0.66 of a degree of latitude at Paris, and assigning in raw
            degrees stretches every cell east-west.
        confidence: edge confidence. Defaults by whether seeds were given.
        defer_elevation: leave cabinet elevation at 0 for a later ground
            lookup. Deriving it from the members puts the cabinet above the
            lowest asset it feeds and silently kills the cascade -- the same
            trap as in `paris.infer_cabinets`, and the default is to avoid
            it rather than to document it.

    Returns:
        (cabinets, dependencies, report). The report carries the capacity
        distribution and whether the seeds were published or inferred.
    """
    if not street_assets:
        return [], [], {"n_cabinets": 0, "seeds": "none", "n_assets": 0}

    published = seeds is not None
    if confidence is None:
        confidence = (
            PUBLISHED_SEED_CONFIDENCE if published else INFERRED_SEED_CONFIDENCE
        )

    scaled = np.column_stack([
        np.array([a.x for a in street_assets]) * lon_scale,
        np.array([a.y for a in street_assets]),
    ])

    if published:
        centres = np.asarray(seeds, dtype=float).copy()
        if centres.ndim != 2 or centres.shape[1] != 2:
            raise ValueError(f"seeds must be (k, 2), got {centres.shape}")
        centres[:, 0] *= lon_scale
    else:
        k = max(1, round(len(street_assets) / max(lamps_per_cabinet, 1)))
        centres = kmeans_seeds(scaled, k, seed=seed)

    labels = nearest_seed(scaled, centres)

    cabinets: list[Asset] = []
    deps: list[Dependency] = []
    counts: list[int] = []
    for i in range(len(centres)):
        members = [a for a, lab in zip(street_assets, labels) if lab == i]
        counts.append(len(members))
        if not members:
            # A published cabinet that feeds nothing in this box is real but
            # out of scope; dropping it keeps it from scoring as an asset
            # with no service to lose.
            continue
        cabinet = Asset(
            id=f"feeder_cabinet-voronoi-{i:04d}",
            kind="feeder_cabinet",
            x=float(centres[i, 0] / lon_scale),
            y=float(centres[i, 1]),
            # Median, matching the Hilbert path. The minimum would be the
            # lowest point anywhere in the cell, which the cabinet is not at,
            # and it would invert the pre-flight's conservatism: that screen
            # must err towards saying a configuration will NOT activate, so
            # that a positive verdict survives the real ground lookup.
            elevation=0.0 if defer_elevation else float(
                np.median([m.elevation for m in members])
            ),
            threshold_m=0.25,
            sector="Energy",
            requires=frozenset({ELECTRIC}),
            provides=frozenset({ELECTRIC}),
        )
        cabinets.append(cabinet)
        for member in members:
            deps.append(
                Dependency(cabinet.id, member.id, strength=1.0,
                           confidence=confidence, service_type=ELECTRIC)
            )

    return cabinets, deps, capacity_report(counts, published, confidence)


def capacity_report(
    counts: list[int], published: bool, confidence: float
) -> dict:
    """Service-area sizes, so an over-subscribed cell is visible.

    A Voronoi partition respects geometry, not electrical capacity. One
    source in a dense quarter can collect several hundred lamps, which is
    not a cabinet any distributor would install. Reporting the spread is
    cheaper and more honest than imposing a cap the data cannot justify.
    """
    non_empty = [c for c in counts if c]
    if not non_empty:
        return {"n_cabinets": 0, "seeds": "published" if published else "inferred"}
    arr = np.array(non_empty)
    return {
        "n_cabinets": len(non_empty),
        "n_empty_seeds": len(counts) - len(non_empty),
        "seeds": "published" if published else "inferred",
        "confidence": confidence,
        "assets_per_cabinet": {
            "min": int(arr.min()),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
            "max": int(arr.max()),
        },
    }


def compare_assignments(
    street_assets: list[Asset],
    hilbert_deps: list[Dependency],
    hilbert_cabinets: list[Asset],
    lon_scale: float = 1.0,
) -> dict:
    """Measure what the Hilbert runs get wrong, rather than asserting it.

    One check, and it is decidable without knowing the truth: under
    nearest-source assignment every asset is on its nearest cabinet by
    construction, so any asset the Hilbert ordering puts on a *different*
    cabinet than its nearest is an assignment the geometry contradicts.

    This does not prove Voronoi is right -- the real cabling follows streets
    and existing ducts, and neither method sees those. It measures how far
    the Hilbert runs sit from the one assumption both methods share.

    Returns:
        The share misassigned and how much further those assets sit from
        their assigned cabinet than from their nearest one.
    """
    if not hilbert_cabinets or not hilbert_deps:
        return {"comparable": False, "reason": "no inferred cabinets"}

    positions = {a.id: (a.x * lon_scale, a.y) for a in street_assets}
    cab_ids = [c.id for c in hilbert_cabinets]
    cab_index = {cid: i for i, cid in enumerate(cab_ids)}
    centres = np.array([[c.x * lon_scale, c.y] for c in hilbert_cabinets])

    assigned, points = [], []
    for dep in hilbert_deps:
        if dep.downstream in positions and dep.upstream in cab_index:
            assigned.append(cab_index[dep.upstream])
            points.append(positions[dep.downstream])
    if not points:
        return {"comparable": False, "reason": "no matching edges"}

    points = np.array(points)
    assigned = np.array(assigned)
    nearest = nearest_seed(points, centres)

    d_assigned = np.linalg.norm(points - centres[assigned], axis=1)
    d_nearest = np.linalg.norm(points - centres[nearest], axis=1)
    wrong = assigned != nearest

    return {
        "comparable": True,
        "n_edges": int(len(points)),
        "share_not_nearest": float(wrong.mean()),
        "median_excess_distance": float(
            np.median(d_assigned[wrong] - d_nearest[wrong]) if wrong.any() else 0.0
        ),
        "max_excess_distance": float(
            (d_assigned[wrong] - d_nearest[wrong]).max() if wrong.any() else 0.0
        ),
    }
