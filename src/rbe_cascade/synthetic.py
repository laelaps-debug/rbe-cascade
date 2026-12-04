"""A synthetic city, for running the method on something reproducible.

No municipality's asset register is public at the resolution this needs, and
the ones that exist are not redistributable. So the demonstration runs on an
invented city whose structure is chosen to resemble the real thing in the
ways that matter here: street furniture hangs off a small number of feeder
cabinets, cabinets hang off fewer substations, and the records of which hangs
off which get progressively worse as you go down the hierarchy.

That last property is the one to keep in view. Energy assets are surveyed
because somebody is liable for them; the dependency of a given street light
on a given cabinet is frequently inferred from proximity, and the confidence
values here say so.

Everything in this file is invented. No figure produced from it is a
measurement.
"""

from __future__ import annotations

import numpy as np

from .network import (
    COMMUNICATION,
    ELECTRIC,
    Asset,
    AssetNetwork,
    Dependency,
)

# Urban Sectors, in the sense of CWA 18284:2026 §3.26 -- these become the
# Macro Categories of the assessment.
SECTOR_ENERGY = "Energy"
SECTOR_TRANSPORT = "Transport"
SECTOR_ICT = "Information and Communication Technologies"

# Depth at which each asset class fails, in metres of standing water.
# Ground-mounted electrical plant goes first; a column-mounted lamp survives
# until the water reaches its base compartment.
FAILURE_THRESHOLD_M = {
    "substation": 0.45,
    "feeder_cabinet": 0.25,
    "comms_node": 0.30,
    "traffic_signal": 0.40,
    "cctv": 0.70,
    "streetlight": 0.55,
}

SECTOR_OF = {
    "substation": SECTOR_ENERGY,
    "feeder_cabinet": SECTOR_ENERGY,
    "comms_node": SECTOR_ICT,
    "cctv": SECTOR_ICT,
    "traffic_signal": SECTOR_TRANSPORT,
    "streetlight": SECTOR_TRANSPORT,
}

# What each class supplies and what it actually needs, in the sense of
# Hahmann and Kedrowski's `requiresUtilityType`. A street light needs power
# and nothing else; a CCTV camera needs power AND a data path, which is why
# it is the asset that shows the filter doing real work. Stating these means
# a reachability edge is not mistaken for a dependency: see
# `AssetNetwork.filter_by_service_type`.
PROVIDES = {
    "substation": frozenset({ELECTRIC}),
    "feeder_cabinet": frozenset({ELECTRIC}),
    "comms_node": frozenset({COMMUNICATION}),
    "cctv": frozenset(),
    "traffic_signal": frozenset(),
    "streetlight": frozenset(),
}

REQUIRES = {
    "substation": frozenset(),
    "feeder_cabinet": frozenset({ELECTRIC}),
    "comms_node": frozenset({ELECTRIC}),
    "cctv": frozenset({ELECTRIC, COMMUNICATION}),
    "traffic_signal": frozenset({ELECTRIC}),
    "streetlight": frozenset({ELECTRIC}),
}


def build_city(
    seed: int = 20261128,
    n_substations: int = 3,
    cabinets_per_substation: int = 6,
    lights_per_cabinet: int = 14,
    signals_per_cabinet: int = 2,
    cctv_per_cabinet: int = 1,
    extent_m: float = 2000.0,
    receptors: bool = True,
) -> AssetNetwork:
    """Generate the asset network.

    Terrain is a valley running west to east with a low corridor through the
    middle, so that elevation correlates with position and flooding hits a
    contiguous band of assets rather than a random scatter. That correlation
    matters: it is what makes failures cluster, and clustered failure is the
    case where independent assessment and cascade-aware assessment diverge.
    """
    rng = np.random.default_rng(seed)
    assets: list[Asset] = []
    deps: list[Dependency] = []

    def elevation_at(x: float, y: float) -> float:
        # Valley floor along y = extent/2, rising towards both edges, with a
        # gentle downstream gradient west to east and metre-scale roughness.
        across = abs(y - extent_m / 2.0) / (extent_m / 2.0)
        return float(
            4.0 + 11.0 * across**1.6 - 2.0 * (x / extent_m) + rng.normal(0, 0.35)
        )

    def place(kind: str, x: float, y: float, idx: int) -> Asset:
        x = float(np.clip(x, 0, extent_m))
        y = float(np.clip(y, 0, extent_m))
        asset = Asset(
            id=f"{kind}-{idx:03d}",
            kind=kind,
            x=x,
            y=y,
            elevation=elevation_at(x, y),
            threshold_m=FAILURE_THRESHOLD_M[kind],
            sector=SECTOR_OF[kind],
            requires=REQUIRES[kind],
            provides=PROVIDES[kind],
        )
        assets.append(asset)
        return asset

    counters = {k: 0 for k in FAILURE_THRESHOLD_M}

    def next_id(kind: str) -> int:
        counters[kind] += 1
        return counters[kind]

    for s in range(n_substations):
        sx = extent_m * (s + 0.5) / n_substations
        sy = extent_m / 2.0 + rng.normal(0, 240)
        sub = place("substation", sx, sy, next_id("substation"))

        # One comms node per substation, co-sited as they usually are.
        comms = place(
            "comms_node", sx + rng.normal(0, 60), sy + rng.normal(0, 60),
            next_id("comms_node"),
        )
        # Co-sited plant is documented: high confidence.
        deps.append(Dependency(sub.id, comms.id, strength=0.95, confidence=0.95,
                       service_type=ELECTRIC))

        for _ in range(cabinets_per_substation):
            cx = sx + rng.normal(0, 320)
            cy = sy + rng.normal(0, 300)
            cab = place("feeder_cabinet", cx, cy, next_id("feeder_cabinet"))
            # Substation to cabinet is in the network operator's records.
            deps.append(
                Dependency(sub.id, cab.id, strength=0.98, confidence=0.92,
                           service_type=ELECTRIC)
            )

            for _ in range(lights_per_cabinet):
                light = place(
                    "streetlight", cx + rng.normal(0, 120),
                    cy + rng.normal(0, 120), next_id("streetlight"),
                )
                # Which column is on which cabinet is usually inferred from
                # proximity, not surveyed. This is where the uncertainty is.
                deps.append(
                    Dependency(
                        cab.id, light.id,
                        strength=1.0,
                        confidence=float(rng.uniform(0.45, 0.8)),
                        service_type=ELECTRIC,
                    )
                )

            for _ in range(signals_per_cabinet):
                sig = place(
                    "traffic_signal", cx + rng.normal(0, 150),
                    cy + rng.normal(0, 150), next_id("traffic_signal"),
                )
                deps.append(
                    Dependency(cab.id, sig.id, strength=1.0, confidence=0.85,
                               service_type=ELECTRIC)
                )

            for _ in range(cctv_per_cabinet):
                cam = place(
                    "cctv", cx + rng.normal(0, 150), cy + rng.normal(0, 150),
                    next_id("cctv"),
                )
                # A camera needs both power and backhaul, so it carries two
                # dependencies and fails if either is lost.
                deps.append(
                    Dependency(cab.id, cam.id, strength=1.0, confidence=0.80,
                               service_type=ELECTRIC)
                )
                deps.append(
                    Dependency(comms.id, cam.id, strength=0.9, confidence=0.6,
                               service_type=COMMUNICATION)
                )

    # Places people use. Without them the Overall Risk Value is a statement
    # about lamps, and CWA 18284:2026 assesses exposed elements -- §3.11,
    # the people and systems present in hazard-prone areas. A school is one
    # in the sense the standard means; a lamp only in the thin sense that it
    # is property.
    if receptors:
        from .receptors import RECEPTOR_KINDS, connect_receptors

        cabinets = [a for a in assets if a.kind == "feeder_cabinet"]
        people_by_kind = {
            "school": (180, 620), "childcare": (25, 80),
            "care_home": (40, 110), "emergency_shelter": (0, 0),
        }
        receptor_assets: list[Asset] = []
        for kind, count in (("school", 8), ("childcare", 12),
                            ("care_home", 4), ("emergency_shelter", 3)):
            spec = RECEPTOR_KINDS[kind]
            for _ in range(count):
                x = float(rng.uniform(0, extent_m))
                y = float(rng.uniform(0, extent_m))
                low, high = people_by_kind[kind]
                # Two in five carry no headcount, which is the normal state
                # of municipal registers and the case the reporting has to
                # survive: unknown is not zero.
                served = (float(rng.integers(low, high + 1))
                          if high and rng.random() > 0.4 else None)
                counters[kind] = counters.get(kind, 0) + 1
                receptor_assets.append(Asset(
                    id=f"{kind}-{counters[kind]:03d}", kind=kind,
                    x=x, y=y, elevation=elevation_at(x, y),
                    threshold_m=spec.threshold_m, sector=spec.sector,
                    requires=spec.requires, receptor=True, people=served,
                ))
        assets.extend(receptor_assets)
        deps.extend(connect_receptors(
            receptor_assets, cabinets, confidence=0.55
        ))

    return AssetNetwork(assets=assets, dependencies=deps)
