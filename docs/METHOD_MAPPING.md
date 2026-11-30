# Clause-by-clause mapping

Where each published equation and rule of CWA 18284:2026 is implemented, so
that the implementation can be checked against the document rather than
taken on trust. Everything in the first table is the published method;
everything in the second is the proposed extension.

## Published method

| Clause | Equation | Implementation | Tests |
|---|---|---|---|
| §4.4.2 | (2) higher-is-better normalisation | `normalise.normalise_higher_is_better` | `TestPublishedFormulas` |
| §4.4.2 | (3) lower-is-better normalisation | `normalise.normalise_lower_is_better` | `TestPublishedFormulas` |
| §4.4.2 | capping outside benchmarks | both of the above, and `Benchmarks.normalise` | `test_values_beyond_benchmarks_are_capped` |
| §4.4.2 | Table 1 interpretation bands | `normalise.NORMALISATION_BANDS`, `normalise.band` | `TestBands` |
| §4.4.2 | Table 2 qualitative scheme | `normalise.QUALITATIVE_SCORES`, `normalise.qualitative` | `TestQualitative` |
| §4.4.3.2 | (4) Hazard Value | `method.Issue.hazard_value` | `test_hazard_value_shared_across_the_issue` |
| §4.4.3.3 | (5) Exposure Value | `method.RiskCategory.exposure_value` | `TestEquations456` |
| §4.4.3.4 | (6) Vulnerability Value | `method.RiskCategory.vulnerability_value` | `TestEquations456` |
| §4.4.3.5 | (7) Risk Value, weighted geometric mean | `method.risk_value` | `TestEquation7` |
| §4.4.3.6 | (8) Macro Category aggregation | `method.MacroCategory.risk_value` | `TestHierarchy` |
| §4.4.3.7 | (9) Issue aggregation | `method.Issue.risk_value` | `TestHierarchy` |
| §4.4.3.8 | (10) Overall Risk Value | `method.Assessment.overall_risk_value` | `TestHierarchy` |
| §4.4.3.8 | compensation warning | — | `test_aggregation_hides_a_critical_risk_category` |
| §4.5.2 | (11) cross-hazard, Exposed Element | `method.cross_hazard_value` | `TestCrossHazard` |
| §4.5.3 | (12) cross-hazard, Macro Category | `method.cross_hazard_value` | `TestCrossHazard` |
| §4.7.2 | (13) time-indexed Risk Value | `method.risk_value` with time-indexed inputs | `TestHierarchy` |
| §4.7.3.1 | (14)-(17) response effectiveness | `method.response_effectiveness` | `TestResponseEffectiveness` |
| §4.7.3.2 | (18) relative response effectiveness | `method.relative_response_effectiveness` | `TestResponseEffectiveness` |
| §4.7.4 | (19)-(23) residual risk | `method.residual_risk` | `TestResponseEffectiveness` |
| §4.7.4 | (20) baseline = effectiveness + residual | — | `test_equation_20_decomposition_holds` |
| §3.22, §4.3.1 | Risk Category structure | `method.RiskCategory` | `TestHierarchy` |
| §3.26, §4.3.1 | Macro Category / Urban Sector | `method.MacroCategory`, `synthetic.SECTOR_*` | `TestHierarchy` |
| §4.3.2 | five-level hierarchy | `method.Assessment` through `WeightedIndicator` | `test_disaggregated_covers_every_level` |

Weight constraints (0 <= w <= 1, summing to 1) are enforced once in
`method.aggregate_weighted` and tested in `TestWeights`.

## Annex D — reference criteria and indicators

Table D.2 (Floods), Key Risk Category B2.4 "Damage risk for road transport
network". Codes, criterion names, units and directions of performance are
as printed; the computation rules follow the Assessment methodology column.

| Code | Criterion | Unit | Dir | Implementation | Tests |
|---|---|---|---|---|---|
| B2.4.v1 | Road Foundation Stability and Design | % | LIB | Declared, reported unavailable | `test_vulnerability_coverage_reports_the_missing_indicator` |
| B2.4.v2 | Alternative Routes for Critical Connections | % | LIB | `roads.b2_4_v2_no_alternative_share` | `TestB24V2`, `TestAlternativeRoutes` |
| B2.4-e1 | Length of road transportation network | m/km² | LIB | `roads.b2_4_e1_network_density` | `TestExposureIndicators` |
| B2.4-e2 | Elevation of Infrastructure | % | LIB | `roads.b2_4_e2_low_lying_share` | `TestExposureIndicators` |
| B2.1.v4 | Operational Redundancy and Resilience | % | HIB | `roads.b2_1_v4_redundancy_share` | `test_b2_1_v4_is_the_complement` |

B2.1.v4 belongs to a different Key Risk Category (public transit) and is
implemented because it is the same computation as B2.4.v2 with the opposite
direction of performance; normalising the wrong one inverts the result.

Assembly into a Risk Category is `annex_d.assess_b2_4`, and the departures
from the published text are enumerated in `annex_d.DEVIATIONS` and printed
on every run.

## Extension — not in the CWA

| Concept | Implementation | Tests |
|---|---|---|
| Dependency between exposed elements | `network.Dependency`, `network.AssetNetwork` | `TestValidation` |
| Service-loss propagation | `network.propagate` | `TestPropagation` |
| Exact check on acyclic graphs | `network.propagate_exact_dag` | `TestAgainstExactSolution` |
| Cyclic topologies (ring mains) | `network.propagate` | `TestCycles` |
| Topology confidence as uncertainty | `network.propagate_with_confidence_bands` | `TestConfidenceBands` |
| Counterfactual criticality | `network.counterfactual_criticality` | `TestCriticality` |
| Greedy hardening-set selection | `network.greedy_hardening_set` | `TestGreedySelection` |
| Continuous antecedent CN adjustment | `hydrology.conditioned_curve_number` | `TestCurveNumber` |
| SCS-CN runoff | `hydrology.runoff_depth_mm` | `TestRunoff` |
| Per-asset flood depth | `hydrology.flood_field` | `TestFloodField` |
| Depth to failure probability | `hydrology.direct_failure_probability` | `TestFailureProbability` |
| Footprint-based Exposure Value | `hydrology.sector_exposure` | `TestExposureAndHazard` |

## Where the extension enters the published method

At one point only. `pipeline.build_assessment` takes a per-asset
vulnerability array and places it in a Risk Category's
`vulnerability_indicators`. Pass direct physical susceptibility and the
result is the published method; pass cascade service loss and it is the
extension. Nothing in `method.py` or `normalise.py` changes between the two
runs, which is what makes the comparison in the README attributable to the
cascade term alone.
