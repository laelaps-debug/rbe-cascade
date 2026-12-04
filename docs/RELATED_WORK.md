# Related work

## Hahmann & Kedrowski, COSIT 2024

Torsten Hahmann and David K. Kedrowski, "An Ontology and Geospatial Knowledge
Graph for Reasoning About Cascading Failures", *16th International Conference
on Spatial Information Theory (COSIT 2024)*, LIPIcs vol. 315, art. 21.
[doi:10.4230/LIPIcs.COSIT.2024.21](https://doi.org/10.4230/LIPIcs.COSIT.2024.21).
CC BY 4.0. Part of the NSF-funded Urban Flooding Open Knowledge Network
(UF-OKN); ontology and queries at
<https://github.com/UFOKN/Knowledge-Graph>.

The closest published work to this repository, and it approaches the same
problem from the opposite end. They build semantics — an OWL ontology, the
*Utility Connection Pattern* — and let a reasoner derive the cascade. This
repository builds a probabilistic propagation and leaves the semantics
implicit. Neither subsumes the other.

Their test bed is Hamilton County, Ohio (~150 utility assets, ~600 non-utility
features, FEMA National Flood Hazard Layer).

### What this repository took from it

**Critical dependence, not reachability.** Their central move is

```
assetCriticallyServes = assetServes ∩ assetOfTypeRequiredBy
```

Stated plainly in §2: transitive propagation "can go too far when an asset
serves an entire service area… not all features therein actually depend on
all services." A drinking-water outage must not affect electric or
communication assets, because those do not rely on a water supply.

This repository had no equivalent. `Dependency` recorded *that* something
depended, never on *what kind of service*. It was harmless only because the
graph held one utility: cabinet → lamp, where every edge is trivially
type-correct. It would have become a silent overstatement the moment water or
telecommunications entered the graph — which Annex C Table C.2 requires, since
it lists B3.9 Substations and the whole of B4 Water as flood Key Risk
Categories.

Implemented as `Asset.requires`, `Dependency.service_type` and
`AssetNetwork.filter_by_service_type`, applied in `pipeline.compare`. It drops
nothing on the present graph, which is the point: the fix lands before the
graph that needs it.

The filter is permissive. An edge with no declared type, or a downstream asset
with no declared requirements, is kept — absent information is not evidence of
independence. `service_type_coverage` reports how much of the graph carried
the annotation, so a reader can tell "checked and clean" from "never checked".

**Service areas.** They model `UtilityServiceArea` as real geometry — Voronoi
polygons for electric and water, municipal divisions for medical — so an asset
serves a *region* and membership is a spatial predicate.

Cabinet-to-lamp assignment here was a Hilbert-curve sort cut into fixed-length
runs. A run is contiguous along a one-dimensional curve, not in the plane, so
wherever the curve folds a run straddles the fold. Measured
(`service_areas.compare_assignments`): **about 20% of assets were assigned to
a cabinet that was not their nearest**, stable across every asset count and
group size tried, with a median excess of 20–110 m.

That misassignment scatters a cabinet's dependents away from its own position,
decorrelating them from its flood exposure and **understating the cascade by
roughly a tenth** on the synthetic valley. Correlated exposure is the entire
reason a cascade term is worth having.

`service_areas.build_service_areas` now assigns every asset to its nearest
source, which for a Euclidean metric *is* the Voronoi partition. Sources are
placed by k-means where cabinets are unpublished, or taken as given where a
city publishes them (`cities.PUBLISHED_CABINET_SOURCES`), which raises edge
confidence from 0.45 to 0.75. `method="hilbert"` remains available.

Both in numpy; no new dependency.

### Where this repository goes further

Not a claim of general superiority — the two are aimed at different outputs —
but these are theirs listed as future work (§5) and already present here:

| | Hahmann & Kedrowski | here |
|---|---|---|
| Outage state | binary | continuous `P ∈ [0,1]` |
| Partial outage | future work (§5) | the continuous state |
| Uncertainty on inferred topology | not represented | `confidence` κ per edge, Monte Carlo bands |
| Intervention | not addressed | `counterfactual_criticality`, greedy hardening with a (1−1/e) bound |
| Hydrology | FEMA NFHL taken as given | SCS Curve Number with antecedent moisture |
| Standards alignment | none | CWA 18284:2026 §4.4.2–§4.5, Annex D B2.4 |

One methodological note. Their §3 records that "the FEMA flood plain was
spatially buffered to ensure a sufficient number of assets were actually
affected in our testing" — the hazard was enlarged until it reached something.
This repository does the same thing when asked, and labels the output
`TUNED — rainfall raised until the flood reached something`. The practice is
reasonable; leaving it off the result is what makes it a problem.

### What this repository still lacks

Open, in priority order. The first two are the content of the next deliverable.

1. **Root-cause attribution.** Their headline query answers *why*: a hospital
   has no water, and the root cause is electrical — a pump lost power.
   Figure 2b maps root causes with marker size proportional to the cascade
   each one started. Here, `cascade_contribution` gives the magnitude of
   dependency-borne loss and `greedy_hardening_set` gives what to fix, but
   nothing answers "this asset is dark *because of* that cabinet." The
   backward chain is cheap on the existing graph and is what CWA §5.2
   contextualisation asks for.

2. **End-use features.** They carry ~600 non-utility features — schools,
   childcare, colleges, selected because they serve as emergency shelters —
   and report the share of residences affected. This repository is
   infrastructure serving infrastructure: nothing in the graph is a person, a
   building or a service anyone receives. The CWA's framing is *exposed
   elements* at risk, so this is the gap that most weakens the work as a
   contribution to it.

3. **Time.** Their flood data carries minimum and maximum levels *with
   associated times*. Here the flood is a single planar fill and `duration_h`
   only reports intensity. CWA §4.7 is explicitly about time-varying risk.

4. **Redundancy and alternatives.** Their future work, and not addressed here
   either: two substations feeding one area, backup generators, an urgent care
   centre substituting for a hospital. `strength` can express a weakened
   dependency but there is no N−1 notion.

5. **A published semantic layer.** Their ontology is OWL with SPARQL and the
   inference runs in the triple store. Here, `sector` and the service types
   are bare strings in Python. No SAREF extension for risk or resilience
   exists; this is the obvious place for one.

### Differences that are not gaps

- **Scope of propagation.** They propagate reachability over a typed graph.
  This propagates probability over a weighted graph. Theirs answers "is this
  out?"; this answers "how likely, and how much of that is the cascade?"
- **Service-area semantics.** Their Voronoi cells come from *published* asset
  locations. Paris withholds COD_ARMOIRE, so the seeds here are inferred and
  the cells inherit that uncertainty — which is why `confidence` exists and
  why a city that publishes its cabinets is worth more than any amount of
  further modelling on one that does not.
