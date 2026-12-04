"""Assembling an RBE assessment, with and without the cascade indicator.

Three comparisons are run, each isolating one claim:

1. Cascade vs independent assessment of the same event. Hazard and Exposure
   Values are identical across the two runs and only the vulnerability
   indicator differs, so the whole divergence is attributable to dependency.

2. The same storm over dry and saturated ground. Here the antecedent
   conditioning moves the Hazard and Exposure Values, which the published
   method permits (equation 13) but gives no procedure for.

3. Two hardening strategies under the same budget, scored with the method's
   own response-effectiveness equations (14) and (18).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field as dc_field

import numpy as np

from . import hydrology, method, network as net
from .hydrology import FloodField, RainfallEvent
from .method import Assessment, Issue, MacroCategory, RiskCategory, WeightedIndicator
from .network import AssetNetwork

log = logging.getLogger(__name__)

ISSUE_FLOOD = "B. Flood"


def build_assessment(
    network: AssetNetwork,
    field: FloodField,
    vulnerability: np.ndarray,
    vulnerability_label: str,
    issue_name: str = ISSUE_FLOOD,
) -> Assessment:
    """Assemble a one-Issue assessment from a flood field.

    Risk Categories are formed per (Urban Sector, asset kind) pair, which is
    the §3.22 definition applied to this network: one hazard against one
    exposed element. Within a Macro Category the Risk Categories are equally
    weighted, which §4.4.3.6 permits and a real contextualisation would
    replace with weights reflecting local priorities.

    Args:
        vulnerability: Per-asset vulnerability on [0, 1], already normalised.
            Pass direct failure probability for the published-method baseline
            or cascade service loss for the extension.
        vulnerability_label: Indicator name, carried into the output.
    """
    exposure_by_sector = hydrology.sector_exposure(network, field)
    hv = hydrology.hazard_value(field)

    macro_categories: list[MacroCategory] = []
    for sector, assets in sorted(network.by_sector().items()):
        kinds = sorted({a.kind for a in assets})
        risk_categories: list[RiskCategory] = []
        for kind, weight in zip(kinds, method.equal_weights(len(kinds))):
            members = [a for a in assets if a.kind == kind]
            idx = [network.index(a.id) for a in members]

            exposed_share = float(field.wet_mask[idx].mean())
            mean_vulnerability = float(np.mean(vulnerability[idx]))

            risk_categories.append(
                RiskCategory(
                    name=kind,
                    exposed_element=kind,
                    exposure_indicators=[
                        WeightedIndicator(
                            "share of units within the flood footprint",
                            exposed_share,
                            1.0,
                        )
                    ],
                    vulnerability_indicators=[
                        WeightedIndicator(vulnerability_label, mean_vulnerability, 1.0)
                    ],
                    weight=weight,
                )
            )
        macro_categories.append(
            MacroCategory(name=sector, risk_categories=risk_categories)
        )

    for mc, weight in zip(
        macro_categories, method.equal_weights(len(macro_categories))
    ):
        mc.weight = weight

    # Sector-level exposure is reported for context; the Risk Category values
    # above are what feed equation (5).
    _ = exposure_by_sector

    issue = Issue(
        name=issue_name,
        hazard_indicators=[WeightedIndicator("runoff depth", hv, 1.0)],
        macro_categories=macro_categories,
        weight=1.0,
    )
    return Assessment(name=f"{issue_name} assessment", issues=[issue])


@dataclass
class ComparisonResult:
    """Baseline against cascade-aware, for one event."""

    event: RainfallEvent
    field: FloodField
    baseline: Assessment
    cascade: Assessment
    propagation: net.PropagationResult
    bands: dict[str, np.ndarray]
    dropped_edges: list = dc_field(default_factory=list)
    """Edges the service-type filter removed as non-critical."""

    coverage: dict = dc_field(default_factory=dict)
    """How much of the graph carried the annotation the filter needs.

    An unannotated graph passes the filter untouched, so without this a
    reader cannot tell "checked and clean" from "never checked".
    """

    def cascade_diagnostic(self, network: AssetNetwork) -> str | None:
        """Explain an inert cascade, or return None if it is working.

        A cascade that changes nothing looks exactly like a finding -- every
        column identical, every delta zero -- and reads as "dependency does
        not matter here". Usually it means no asset with anything downstream
        of it is in the footprint, so there was never a source to propagate
        from and the comparison was vacuous rather than negative. Said once,
        plainly, rather than left for the reader to infer from a table of
        zeros.
        """
        has_downstream = {d.upstream for d in network.dependencies}
        if not has_downstream:
            return (
                "no dependencies in the network at all, so the cascade "
                "cannot do anything. Check that cabinet inference ran."
            )

        sources_wet = [
            network.ids()[i]
            for i in range(network.n)
            if network.ids()[i] in has_downstream
            and self.propagation.direct_loss[i] > 0.0
        ]
        if sources_wet:
            return None

        upstream_kinds = sorted({
            a.kind for a in network.assets if a.id in has_downstream
        })
        wet_kinds = sorted({
            network.assets[i].kind
            for i in range(network.n)
            if self.field.wet_mask[i]
        })
        return (
            "CASCADE IS INERT. No asset with anything downstream of it is in "
            "the flood footprint, so nothing propagates and every cascade "
            "figure necessarily equals the published method. This is not a "
            "finding about dependency.\n"
            f"  upstream kinds in the network : {', '.join(upstream_kinds)}\n"
            f"  kinds in the footprint       : {', '.join(wet_kinds) or 'none'}\n"
            "  Most likely cause: the upstream assets sit at elevations the "
            "flood never reaches. Check how their elevation was set."
        )

    def table(self) -> list[dict]:
        base = self.baseline.disaggregated()
        casc = self.cascade.disaggregated()
        rows = []
        for key in base:
            b, c = base[key], casc[key]
            rows.append(
                {
                    "entity": key,
                    "published_method": b,
                    "cascade_aware": c,
                    "absolute_change": c - b,
                    "relative_change_pct": (c - b) / b * 100.0 if b else float("nan"),
                }
            )
        return rows


def compare(
    network: AssetNetwork,
    event: RainfallEvent,
    n_confidence_samples: int = 400,
    seed: int = 0,
) -> ComparisonResult:
    """Run the published method and the cascade extension on one event.

    The graph is filtered to critical dependencies before propagating.
    Reachability is not dependence: an edge only propagates where the
    downstream asset requires the service type the edge carries. On a
    single-utility graph nothing is dropped; on a multi-utility one this is
    what keeps a water outage from darkening a substation.
    """
    coverage = network.service_type_coverage()
    network, dropped = network.filter_by_service_type()
    if dropped:
        log.info(
            "service-type filter dropped %d of %d edges as non-critical",
            len(dropped), len(dropped) + len(network.dependencies),
        )
    field = hydrology.flood_field(network, event)
    direct = hydrology.direct_failure_probability(network, field)
    propagation = net.propagate(network, direct)
    if not propagation.converged:
        raise RuntimeError(
            f"cascade propagation did not converge in {propagation.iterations} "
            f"iterations"
        )
    bands = net.propagate_with_confidence_bands(
        network, direct, n_samples=n_confidence_samples, seed=seed
    )

    return ComparisonResult(
        event=event,
        field=field,
        baseline=build_assessment(
            network, field, direct, "direct physical susceptibility"
        ),
        cascade=build_assessment(
            network, field, propagation.service_loss, "service loss including cascade"
        ),
        propagation=propagation,
        bands=bands,
        dropped_edges=dropped,
        coverage=coverage,
    )


@dataclass
class AntecedentResult:
    """The same storm under different antecedent soil moisture."""

    rows: list[dict]

    def spread(self) -> dict[str, float]:
        risks = [r["cascade_overall_risk"] for r in self.rows]
        return {
            "min": min(risks),
            "max": max(risks),
            "ratio": max(risks) / min(risks) if min(risks) > 0 else float("inf"),
        }


def antecedent_sweep(
    network: AssetNetwork,
    depth_mm: float = 62.0,
    duration_h: float = 6.0,
    moistures: tuple[float, ...] = (0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95),
) -> AntecedentResult:
    """Hold the storm fixed and vary only the antecedent soil moisture.

    Every row is the same rainfall over the same city. What differs is how
    much of it runs off, which changes the footprint, which changes both the
    Hazard Value and the set of assets inside it.
    """
    rows = []
    for sm in moistures:
        event = RainfallEvent(
            name=f"{depth_mm:.0f}mm/{duration_h:.0f}h at SM={sm:.2f}",
            depth_mm=depth_mm,
            duration_h=duration_h,
            soil_moisture=sm,
        )
        field = hydrology.flood_field(network, event)
        direct = hydrology.direct_failure_probability(network, field)
        service = net.propagate(network, direct).service_loss

        baseline = build_assessment(network, field, direct, "direct")
        cascade = build_assessment(network, field, service, "service loss")

        rows.append(
            {
                "soil_moisture": sm,
                "curve_number": field.curve_number,
                "runoff_fraction": field.runoff_fraction,
                "runoff_mm": field.runoff_mm,
                "hazard_value": hydrology.hazard_value(field),
                "assets_in_footprint": int(field.wet_mask.sum()),
                "baseline_overall_risk": baseline.overall_risk_value(),
                "cascade_overall_risk": cascade.overall_risk_value(),
            }
        )
    return AntecedentResult(rows=rows)


@dataclass
class InterventionResult:
    """Two hardening strategies, scored with equations (14) and (18)."""

    baseline_risk: float
    rows: list[dict]
    targeted_assets: dict[str, list[str]]


def compare_interventions(
    network: AssetNetwork, event: RainfallEvent, budget: int = 8
) -> InterventionResult:
    """Harden `budget` assets, chosen two ways, and score both.

    Strategy A ranks by direct failure probability: the assets most likely to
    be damaged. That is the ranking available from the published method,
    which assesses each element independently.

    Strategy B ranks by counterfactual criticality scored one asset at a
    time, and is included because it is the obvious way to use a dependency
    graph and it is not the right one -- the individual effects overlap, so
    the top k individually is not the best set of k.

    Strategy C selects greedily, re-scoring after every pick.

    All three are scored with the method's own response-effectiveness
    equations, so the comparison is made in the published framework rather
    than in one invented for the purpose.

    **The guarantee does not transfer to the headline column, and the two
    objectives must be read together.** `greedy_hardening_set` maximises
    total expected service loss removed, which is submodular and carries the
    usual (1 - 1/e) bound. Response effectiveness is computed on the Overall
    Risk Value, which is the CWA's weighted aggregation up a five-level
    hierarchy -- a different objective, and not one the bound covers. A
    Macro Category of four care homes weighs as much as one of two hundred
    street lights, so an asset count and a Risk Value disagree about what is
    worth protecting, and greedy optimises the count.

    The effect is visible once receptors are in the network: greedy wins on
    service loss removed and can lose by a few tenths of a point on
    response effectiveness. That is not a defect in the selection, it is two
    objectives disagreeing, so both are reported and neither is presented as
    the answer. Optimising the Risk Value directly would lose the guarantee,
    since the CWA aggregation is not submodular.
    """
    field = hydrology.flood_field(network, event)
    direct = hydrology.direct_failure_probability(network, field)
    service = net.propagate(network, direct).service_loss

    baseline_assessment = build_assessment(network, field, service, "service loss")
    rv_t0 = baseline_assessment.overall_risk_value()
    total_loss_t0 = float(service.sum())

    ids = network.ids()
    by_direct = [ids[i] for i in np.argsort(direct)[::-1][:budget]]
    criticality = net.counterfactual_criticality(network, direct)
    by_criticality = list(criticality)[:budget]
    by_greedy = net.greedy_hardening_set(network, direct, budget)

    rows = []
    for label, targets in (
        ("most likely to fail", by_direct),
        ("criticality, ranked", by_criticality),
        ("criticality, greedy", by_greedy),
    ):
        hardened = direct.copy()
        for asset_id in targets:
            hardened[network.index(asset_id)] = 0.0
        service_after = net.propagate(network, hardened).service_loss
        rv_t1 = build_assessment(
            network, field, service_after, "service loss"
        ).overall_risk_value()

        rows.append(
            {
                "strategy": label,
                "risk_t0": rv_t0,
                "risk_t1": rv_t1,
                "response_effectiveness": method.response_effectiveness(rv_t0, rv_t1),
                "relative_pct": method.relative_response_effectiveness(rv_t0, rv_t1),
                "residual_risk": method.residual_risk(rv_t1),
                "assets_hardened": len(targets),
                "total_service_loss_before": total_loss_t0,
                "total_service_loss_after": float(service_after.sum()),
                "service_loss_removed": total_loss_t0 - float(service_after.sum()),
            }
        )

    return InterventionResult(
        baseline_risk=rv_t0,
        rows=rows,
        targeted_assets={
            "most likely to fail": by_direct,
            "criticality, ranked": by_criticality,
            "criticality, greedy": by_greedy,
        },
    )
