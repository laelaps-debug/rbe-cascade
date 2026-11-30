"""Annex D Key Risk Category B2.4, as specified rather than as invented.

CWA 18284:2026 Annex D, "Criteria and Indicators for RNTool Key Risk
Categories", is organised by hazard. Table D.2 covers Floods and defines the
Key Risk Categories B1 Buildings, B2 Transport and B8 Health. This module
implements one of them faithfully:

    B2.4  Damage risk for road transport network

It is implemented because its indicators are computable from open data and
because one of them, B2.4.v2, is a flood-conditioned network-topology
indicator that Annex D classifies as vulnerability. That classification is
load-bearing for the rest of this repository: it is the published method's
own authority for putting a topology property derived under a given flood
into the vulnerability term.

WHAT IS FAITHFUL HERE. The indicator codes, criterion names, indicator
names, units and directions of performance are from Table D.2. The
computation rules follow the Assessment methodology column.

WHAT IS NOT FROM THE CWA. Three things, and they are marked everywhere they
appear:

1. Benchmarks. Table D.2's Benchmarks column carries no values. §5.2.7
   assigns benchmark-setting to the contextualisation process, so the values
   in `CONTEXTUALISED_BENCHMARKS` are this implementation's choices for a
   dense European city and nothing more. Change them and every Risk Value
   changes.
2. Weights. §4.4.3.6 permits equal weighting and requires any departure to
   be justified; equal weights are used, which is a choice and not a finding.
3. Which road connections count as critical. §5.2.4 makes that a
   contextualisation decision. The demonstration marks a band of segments;
   a real assessment would name them.

WHAT CANNOT BE COMPUTED. B2.4.v1, road foundation stability, needs an
engineering condition survey that no open dataset carries. It is declared in
the specification and reported as unavailable rather than quietly dropped or
filled with a plausible number, and the coverage figure on every result says
how much of the specified vulnerability weight was actually assessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .method import RiskCategory, WeightedIndicator, equal_weights
from .normalise import Benchmarks
from .roads import (
    DEFAULT_MAX_EXTRA_MINUTES,
    DEFAULT_SPEED_KMH,
    RoadNetwork,
    b2_4_e1_network_density,
    b2_4_e2_low_lying_share,
    b2_4_v2_no_alternative_share,
)


class Component(str, Enum):
    """Which term of equation (7) an indicator feeds."""

    HAZARD = "hazard"
    EXPOSURE = "exposure"
    VULNERABILITY = "vulnerability"


class Performance(str, Enum):
    """Annex D direction-of-performance codes, as the table's footnote gives
    them."""

    HIB = "higher is better"
    LIB = "lower is better"
    QI = "qualitative"


#: Departures from the published text, recorded rather than silently applied.
DEVIATIONS: tuple[str, ...] = (
    "Table D.2 gives the code B2.4-e1 to two different indicators: 'Length of "
    "road transportation network' and 'Elevation of Infrastructure'. The "
    "duplicate is in the published text. The elevation indicator is reported "
    "here as B2.4-e2 so the two can be distinguished.",
    "Annex D's Benchmarks column is empty for B2.4. The benchmarks used here "
    "are contextualisation choices (§5.2.7), not CWA values.",
    "B2.4.v1 (road foundation stability) requires a condition survey and is "
    "reported as unavailable; the vulnerability coverage figure says so.",
    "B2.4.v2's detour tolerance is expressed in Annex D in minutes. "
    "Converting a detour length into minutes needs an assumed speed, which "
    "the Annex does not give; 25 km/h is used and is a choice.",
)


@dataclass(frozen=True)
class IndicatorSpec:
    """One row of Annex D Table D.2.

    Attributes:
        code: The code as printed, e.g. "B2.4.v2".
        criterion: The Criterion column.
        indicator: The Indicator column.
        unit: The Unit column, as printed.
        performance: The direction code from the table's footnote.
        component: Which term of equation (7) it feeds — inferred from the
            code, where `.v` marks vulnerability and `-e` exposure.
        note: Anything a reader needs in order to trust the number.
    """

    code: str
    criterion: str
    indicator: str
    unit: str
    performance: Performance
    component: Component
    note: str = ""


#: B2.4 "Damage risk for road transport network", Annex D Table D.2.
#: Order follows the table.
B2_4_SPEC: tuple[IndicatorSpec, ...] = (
    IndicatorSpec(
        code="B2.4.v1",
        criterion="Road Foundation Stability and Design",
        indicator=(
            "Length of roads with poor foundation integrity in flood-prone "
            "zones over total road length in those zones"
        ),
        unit="%",
        performance=Performance.LIB,
        component=Component.VULNERABILITY,
        note="Requires an engineering condition survey; no open source.",
    ),
    IndicatorSpec(
        code="B2.4.v2",
        criterion="Alternative Routes for Critical Connections",
        indicator=(
            "Length of critical road segments with no alternative route "
            "during flooding over total length of the concerned routes"
        ),
        unit="%",
        performance=Performance.LIB,
        component=Component.VULNERABILITY,
        note=(
            "Flood-conditioned network topology, classified by Annex D as "
            "vulnerability. Computed by removing flooded segments and "
            "testing connectivity with a detour tolerance."
        ),
    ),
    IndicatorSpec(
        code="B2.4-e1",
        criterion="Length of road transportation network",
        indicator="Total road length within the urban boundary over urban area",
        unit="m/km²",
        performance=Performance.LIB,
        component=Component.EXPOSURE,
    ),
    IndicatorSpec(
        code="B2.4-e2",
        criterion="Elevation of Infrastructure",
        indicator=(
            "Share of road length at or below the local flood elevation "
            "benchmark"
        ),
        unit="%",
        performance=Performance.LIB,
        component=Component.EXPOSURE,
        note="Printed in Table D.2 as B2.4-e1; see DEVIATIONS.",
    ),
)

#: Contextualisation benchmarks (optimal, critical). NOT CWA values.
#: Chosen for a dense European city; every one is arguable and all of them
#: are inputs a real contextualisation would set with local stakeholders.
CONTEXTUALISED_BENCHMARKS: dict[str, Benchmarks] = {
    # Every critical connection keeps an alternative, versus none does.
    "B2.4.v2": Benchmarks(optimal=0.0, critical=100.0, name="B2.4.v2"),
    # 6 km of road per km² is sparse suburban; 20 km/km² is dense core.
    "B2.4-e1": Benchmarks(optimal=6_000.0, critical=20_000.0, name="B2.4-e1"),
    # No road below the benchmark, versus a third of the network below it.
    "B2.4-e2": Benchmarks(optimal=0.0, critical=33.0, name="B2.4-e2"),
}


@dataclass
class IndicatorResult:
    """A computed indicator, or a declared absence."""

    spec: IndicatorSpec
    raw: float | None
    normalised: float | None
    available: bool
    detail: str = ""

    @property
    def code(self) -> str:
        return self.spec.code


@dataclass
class ComponentResult:
    """One term of equation (7), with how much of it was actually assessed."""

    component: Component
    value: float
    results: list[IndicatorResult]

    @property
    def specified(self) -> int:
        return len(self.results)

    @property
    def computed(self) -> int:
        return sum(1 for r in self.results if r.available)

    @property
    def coverage(self) -> float:
        """Share of the specified indicators that carry a value.

        Reported with every assessment. A Vulnerability Value built from one
        of two specified indicators is not wrong, but it is not the same
        claim as one built from both, and the difference should not have to
        be inferred.
        """
        return self.computed / self.specified if self.specified else 0.0

    def unavailable_codes(self) -> list[str]:
        return [r.code for r in self.results if not r.available]


def _aggregate(component: Component, results: list[IndicatorResult]) -> ComponentResult:
    """Weighted sum over the available indicators, weights renormalised.

    §4.4.3.4 requires the weights of a component's indicators to sum to 1.
    When a specified indicator has no data, the remaining weights are
    renormalised over what is left, which keeps the constraint satisfied and
    is the only option short of refusing to produce a value at all. The cost
    is that the missing indicator is treated as if it would have scored like
    the average of the others, which is an assumption and not a measurement —
    hence `coverage`.
    """
    available = [r for r in results if r.available and r.normalised is not None]
    if not available:
        raise ValueError(
            f"no {component.value} indicator could be computed; "
            f"specified: {[r.code for r in results]}"
        )
    weights = equal_weights(len(available))
    value = float(sum(r.normalised * w for r, w in zip(available, weights)))
    return ComponentResult(component=component, value=value, results=results)


@dataclass
class B24Assessment:
    """A full B2.4 assessment, ready to enter equation (7)."""

    exposure: ComponentResult
    vulnerability: ComponentResult
    flood_level_m: float
    deviations: tuple[str, ...] = field(default=DEVIATIONS)

    def risk_category(self, weight: float = 1.0) -> RiskCategory:
        """Hand the assessed values to `method.py` unchanged.

        The indicators arrive already normalised, so each enters its
        component with the renormalised weight the aggregation above used.
        """
        def to_indicators(result: ComponentResult) -> list[WeightedIndicator]:
            available = [
                r for r in result.results
                if r.available and r.normalised is not None
            ]
            weights = equal_weights(len(available))
            return [
                WeightedIndicator(r.code, float(r.normalised), w)
                for r, w in zip(available, weights)
            ]

        return RiskCategory(
            name="B2.4",
            exposed_element="road transport network",
            exposure_indicators=to_indicators(self.exposure),
            vulnerability_indicators=to_indicators(self.vulnerability),
            weight=weight,
        )

    def report(self) -> str:
        lines = [
            "B2.4 Damage risk for road transport network",
            "  (CWA 18284:2026 Annex D, Table D.2 — Floods)",
            f"  flood elevation benchmark: {self.flood_level_m:.2f} m",
            "",
        ]
        for result in (self.exposure, self.vulnerability):
            lines.append(
                f"  {result.component.value.upper()}  "
                f"value {result.value:.4f}   "
                f"coverage {result.computed}/{result.specified} specified "
                f"indicators"
            )
            for r in result.results:
                if r.available:
                    lines.append(
                        f"    {r.code:<10} {r.raw:>12,.2f} {r.spec.unit:<7} "
                        f"→ {r.normalised:.4f}  "
                        f"[{r.spec.performance.name}]  {r.spec.criterion}"
                    )
                else:
                    lines.append(
                        f"    {r.code:<10} {'UNAVAILABLE':>12}         "
                        f"           {r.spec.criterion}"
                    )
                if r.detail:
                    lines.append(f"               {r.detail}")
            lines.append("")
        return "\n".join(lines)


def assess_b2_4(
    network: RoadNetwork,
    flood_level_m: float,
    urban_area_km2: float,
    benchmarks: dict[str, Benchmarks] | None = None,
    max_extra_minutes: float = DEFAULT_MAX_EXTRA_MINUTES,
    speed_kmh: float = DEFAULT_SPEED_KMH,
) -> B24Assessment:
    """Compute Annex D B2.4 for one road network under one flood level.

    Args:
        network: Roads already clipped to the urban boundary, with per-segment
            elevation and criticality.
        flood_level_m: The local flood elevation benchmark. Annex D refers to
            one without defining it; here it is the water surface from
            `hydrology.flood_field`, or a value from a published flood map
            such as the TRI depth rasters.
        urban_area_km2: Area of the same boundary the network is clipped to.
        benchmarks: Normalisation benchmarks per indicator code. Defaults to
            `CONTEXTUALISED_BENCHMARKS`, which are not CWA values.

    Returns:
        A `B24Assessment`. Check `.vulnerability.coverage` before quoting the
        Risk Value anywhere.
    """
    marks = benchmarks or CONTEXTUALISED_BENCHMARKS
    by_code = {spec.code: spec for spec in B2_4_SPEC}

    def result(code: str, raw: float | None, detail: str = "") -> IndicatorResult:
        spec = by_code[code]
        if raw is None:
            return IndicatorResult(spec, None, None, False, detail)
        normalised = float(marks[code].normalise(raw))
        return IndicatorResult(spec, raw, normalised, True, detail)

    # --- vulnerability ----------------------------------------------------
    v1 = result(
        "B2.4.v1", None,
        "needs a road foundation condition survey; not in any open dataset",
    )

    if not network.critical_segments():
        v2 = result(
            "B2.4.v2", None,
            "no segment marked critical, so the indicator has no denominator; "
            "naming critical connections is a contextualisation step (§5.2.4)",
        )
    else:
        share = b2_4_v2_no_alternative_share(
            network, flood_level_m, max_extra_minutes, speed_kmh
        )
        v2 = result(
            "B2.4.v2", share,
            f"{len(network.critical_segments())} critical segments, "
            f"{max_extra_minutes:.0f} min tolerance at {speed_kmh:.0f} km/h",
        )

    # --- exposure ---------------------------------------------------------
    e1 = result("B2.4-e1", b2_4_e1_network_density(network, urban_area_km2))
    e2 = result(
        "B2.4-e2", b2_4_e2_low_lying_share(network, flood_level_m),
        f"{len(network.flooded(flood_level_m))} of {len(network.segments)} "
        f"segments at or below the benchmark",
    )

    return B24Assessment(
        exposure=_aggregate(Component.EXPOSURE, [e1, e2]),
        vulnerability=_aggregate(Component.VULNERABILITY, [v1, v2]),
        flood_level_m=flood_level_m,
    )
