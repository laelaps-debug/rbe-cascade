"""Antecedent soil moisture, runoff and per-asset flood depth.

The point of this layer is narrow. CWA 18284:2026 defines exposure as the
presence of elements "in places and settings potentially affected by the
specified hazard" (§3.11, §4.4.3.3). For a flood, the extent of that setting
is not a fixed property of the terrain -- the same rainfall over dry ground
and over saturated ground produces different footprints, so a different set
of assets falls inside it.

The method already allows for this. Equation (13) carries EV_t, HV_t and VV_t
at a reference time t, and §4.7.2 states that exposure may change over time.
What it does not supply is any method for computing a time-varying Exposure
Value; §4.4.3.3.1 assesses exposure by counting units or surface-area
percentages, which is a static reading. This module supplies one way to
compute it.

The runoff model is SCS Curve Number, which is standard, published and
crude. Its usual antecedent moisture adjustment picks one of three discrete
classes from the previous five days of rainfall. Here the adjustment is made
continuous and driven by observed soil moisture instead, which is the only
methodological novelty in the file and the reason it exists.

The ponding model is a planar fill over the elevation field. That is a
first-order flood-extent proxy, not hydraulic routing: it has no momentum, no
drainage network and no time dimension, and it will misplace water wherever
those matter. It is adequate for demonstrating that the Exposure Value moves
with antecedent conditions, and inadequate for any operational use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import AssetNetwork

# Fraction of potential maximum retention lost to interception, depression
# storage and infiltration before runoff begins. The classical SCS value is
# 0.2; 0.05 fits observations better in most re-analyses. Kept explicit
# because it changes results materially and is a modelling choice, not a
# constant of nature.
INITIAL_ABSTRACTION_RATIO = 0.05


@dataclass(frozen=True)
class RainfallEvent:
    """A storm.

    Attributes:
        name: Label for reporting.
        depth_mm: Total rainfall depth.
        duration_h: Duration, used only for reporting intensity.
        soil_moisture: Volumetric soil moisture as a fraction of saturation,
            in [0, 1], as a satellite soil-moisture product would report it.
    """

    name: str
    depth_mm: float
    duration_h: float
    soil_moisture: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.soil_moisture <= 1.0:
            raise ValueError(
                f"soil moisture is a saturation fraction in [0, 1], "
                f"got {self.soil_moisture}"
            )
        if self.depth_mm < 0 or self.duration_h <= 0:
            raise ValueError("rainfall depth must be >= 0 and duration > 0")

    @property
    def intensity_mm_per_h(self) -> float:
        return self.depth_mm / self.duration_h


def curve_number_dry(cn2: float) -> float:
    """CN for antecedent moisture condition I (dry), from the AMC II value.

    Standard SCS conversion, Chow et al., Applied Hydrology.
    """
    return 4.2 * cn2 / (10.0 - 0.058 * cn2)


def curve_number_wet(cn2: float) -> float:
    """CN for antecedent moisture condition III (saturated), from AMC II."""
    return 23.0 * cn2 / (10.0 + 0.13 * cn2)


def conditioned_curve_number(cn2: float, soil_moisture: float) -> float:
    """Interpolate the curve number continuously on observed soil moisture.

    The textbook procedure jumps between three discrete antecedent classes
    selected from five-day antecedent rainfall. Satellite soil moisture is a
    continuous observation available everywhere at roughly daily cadence, so
    the discretisation is an artefact of what was measurable when the method
    was written rather than anything physical.

    A soil moisture of 0.5 reproduces the AMC II curve number exactly, so the
    conditioned model reduces to the standard one at mid-range moisture.

    Args:
        cn2: Curve number for average antecedent conditions (AMC II).
        soil_moisture: Saturation fraction in [0, 1].
    """
    if not 0 < cn2 <= 100:
        raise ValueError(f"curve number must lie in (0, 100], got {cn2}")
    cn1, cn3 = curve_number_dry(cn2), curve_number_wet(cn2)
    if soil_moisture <= 0.5:
        t = soil_moisture / 0.5
        return float(cn1 + t * (cn2 - cn1))
    t = (soil_moisture - 0.5) / 0.5
    return float(cn2 + t * (cn3 - cn2))


def runoff_depth_mm(rainfall_mm: float, curve_number: float) -> float:
    """SCS-CN direct runoff depth.

        S  = 25400 / CN - 254
        Ia = lambda * S
        Q  = (P - Ia)^2 / (P - Ia + S)   for P > Ia, else 0
    """
    s = 25400.0 / curve_number - 254.0
    ia = INITIAL_ABSTRACTION_RATIO * s
    if rainfall_mm <= ia:
        return 0.0
    excess = rainfall_mm - ia
    return float(excess**2 / (excess + s))


def runoff_fraction(event: RainfallEvent, curve_number_amc2: float) -> float:
    """Share of rainfall that becomes direct runoff, given antecedent state."""
    if event.depth_mm == 0:
        return 0.0
    cn = conditioned_curve_number(curve_number_amc2, event.soil_moisture)
    return runoff_depth_mm(event.depth_mm, cn) / event.depth_mm


@dataclass
class FloodField:
    """Water depth at every asset, for one event."""

    depths_m: np.ndarray
    water_level_m: float
    runoff_mm: float
    runoff_fraction: float
    curve_number: float
    event: RainfallEvent
    ids: list[str]

    @property
    def wet_mask(self) -> np.ndarray:
        return self.depths_m > 0.0

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.ids, (float(d) for d in self.depths_m)))


def flood_field(
    network: AssetNetwork,
    event: RainfallEvent,
    curve_number_amc2: float = 80.0,
    catchment_area_m2: float | None = None,
    ponding_area_m2: float | None = None,
    catchment_ratio: float = 6.0,
    storage_fraction: float = 0.35,
) -> FloodField:
    """Per-asset water depth for one rainfall event.

    Runoff volume is computed from the SCS-CN model conditioned on the event's
    soil moisture, a fraction of it is taken to pond rather than drain away,
    and the ponded volume is filled against the elevation field to find a
    planar water surface. Depth at each asset is the water surface above its
    own ground level.

    Args:
        network: Supplies asset elevations.
        event: The storm, carrying its antecedent soil moisture.
        curve_number_amc2: Catchment curve number at average antecedent
            conditions. 80 is typical of mixed urban cover.
        catchment_area_m2: Area contributing runoff. For a city in a valley
            this is much larger than the city, because the upstream catchment
            drains through it -- which is why these are separate arguments.
            Conflating the two understates depth by the ratio between them.
            Defaults to `catchment_ratio` times the ponding area.
        ponding_area_m2: Area over which the water is distributed. Defaults
            to the bounding box of the asset positions, which is the right
            behaviour for a real study area whose extent is whatever the
            query returned rather than a number chosen in advance.
        catchment_ratio: Contributing area as a multiple of the ponding area,
            used only when `catchment_area_m2` is not given.
        storage_fraction: Share of runoff that ponds rather than leaving
            through the drainage network. A lumped stand-in for drainage
            capacity, and the crudest assumption in the file.

    Returns:
        A `FloodField`.
    """
    if ponding_area_m2 is None:
        ponding_area_m2 = _extent_area(network)
    if catchment_area_m2 is None:
        catchment_area_m2 = ponding_area_m2 * catchment_ratio

    fraction = runoff_fraction(event, curve_number_amc2)
    runoff_mm = event.depth_mm * fraction
    ponded_volume_m3 = runoff_mm / 1000.0 * catchment_area_m2 * storage_fraction

    elevations = np.array([a.elevation for a in network.assets], dtype=float)
    level = _fill_level(elevations, ponded_volume_m3, ponding_area_m2)
    depths = np.maximum(0.0, level - elevations)

    return FloodField(
        depths_m=depths,
        water_level_m=level,
        runoff_mm=runoff_mm,
        runoff_fraction=fraction,
        curve_number=conditioned_curve_number(
            curve_number_amc2, event.soil_moisture
        ),
        event=event,
        ids=network.ids(),
    )


def _extent_area(network: AssetNetwork) -> float:
    """Bounding-box area of the asset positions, in square metres.

    Assumes positions are already in a metric frame; for Paris data that is
    what `paris.to_local_metres` produces. A floor is applied so that a
    degenerate extent cannot divide by zero downstream.
    """
    xs = np.array([a.x for a in network.assets], dtype=float)
    ys = np.array([a.y for a in network.assets], dtype=float)
    width = max(float(xs.max() - xs.min()), 1.0)
    height = max(float(ys.max() - ys.min()), 1.0)
    return width * height


def _fill_level(
    elevations: np.ndarray, volume_m3: float, area_m2: float
) -> float:
    """Planar water surface holding `volume_m3` over the elevation field.

    Monotone in volume, so bisection converges. The inundated area at a given
    level is estimated as the share of assets below it, scaled by the total
    catchment area -- assets stand in for the terrain, which is reasonable
    where they are spread over it and wrong where they cluster.
    """
    if volume_m3 <= 0:
        return float(elevations.min() - 1.0)

    def stored(level: float) -> float:
        wet = np.maximum(0.0, level - elevations)
        if not np.any(wet > 0):
            return 0.0
        return float(wet.mean() * area_m2)

    low, high = float(elevations.min()), float(elevations.max()) + 50.0
    for _ in range(200):
        mid = 0.5 * (low + high)
        if stored(mid) < volume_m3:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def direct_failure_probability(
    network: AssetNetwork, field: FloodField, steepness: float = 6.0
) -> np.ndarray:
    """Probability each asset fails from submersion alone.

    A logistic in water depth about the asset's own failure threshold, so that
    the transition is graded rather than a step. The gradation stands in for
    everything not modelled -- exact mounting height, enclosure rating,
    whether the cabinet door was shut -- and `steepness` controls how much of
    that uncertainty is admitted. A very large value recovers a hard
    threshold.

    The curve is anchored so that an asset standing in no water has exactly
    zero probability of failing by submersion. A plain logistic does not do
    this -- at zero depth it still returns several percent, which is small
    per asset and substantial once summed over a few hundred of them, and
    which puts assets nowhere near the water at the top of a criticality
    ranking. Subtracting the dry-ground value and rescaling removes the
    artefact while keeping the curve monotone and bounded.

    This is the direct term d(i) in the cascade propagation, and on its own it
    is what the published method would assess as physical vulnerability.
    """
    thresholds = np.array([a.threshold_m for a in network.assets], dtype=float)
    raw = 1.0 / (1.0 + np.exp(-steepness * (field.depths_m - thresholds)))
    dry = 1.0 / (1.0 + np.exp(steepness * thresholds))
    anchored = (raw - dry) / (1.0 - dry)
    return np.where(field.depths_m > 0.0, np.clip(anchored, 0.0, 1.0), 0.0)


def sector_exposure(
    network: AssetNetwork, field: FloodField
) -> dict[str, float]:
    """Exposure Value per Urban Sector: share of its assets in the footprint.

    §4.4.3.3.1 assesses exposure as the count or proportion of units of an
    exposed element that lie within reach of the hazard, normalised against
    thresholds fixed during contextualisation. A proportion is already on
    [0, 1], so it needs no further normalisation -- and because the footprint
    here moves with antecedent soil moisture, so does this value.
    """
    wet = field.wet_mask
    out: dict[str, float] = {}
    for sector, assets in network.by_sector().items():
        idx = [network.index(a.id) for a in assets]
        out[sector] = float(wet[idx].mean())
    return out


def hazard_value(field: FloodField, depth_benchmarks=(0.0, 120.0)) -> float:
    """Normalised Hazard Value for the event (equation 4, single indicator).

    The indicator is runoff depth rather than rainfall depth, because runoff
    is what reaches the assets and it already carries the antecedent
    conditioning. Benchmarks are (optimal, critical) in millimetres and belong
    to contextualisation, not to the method.
    """
    from .normalise import Benchmarks

    optimal, critical = depth_benchmarks
    return float(
        Benchmarks(optimal=optimal, critical=critical, name="runoff").normalise(
            field.runoff_mm
        )
    )
