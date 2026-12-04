# rbe-cascade

A reference implementation of the RBE Method published in **CWA 18284:2026**,
plus a proposed extension: a cascade-aware vulnerability indicator and an
antecedent-conditioned Exposure Value.

The published method assesses each exposed element independently and
aggregates by weighted mean. Nothing in that chain lets one element's Risk
Value depend on another's — so a street light that fails because its feeder
cabinet was submerged is scored as an unrelated bad result, and the fact that
hardening the cabinet would fix both is invisible. This repository quantifies
what that omission costs, on a synthetic city.

```bash
git clone https://github.com/GITHUB_USERNAME/rbe-cascade.git
cd rbe-cascade
pip install -e ".[dev]"
pytest
rbe-cascade                 # synthetic city, no network, no credentials
rbe-cascade --ui            # local web UI: pick an area, check it, run
rbe-cascade --city paris    # Ville de Paris open data
```

386 tests, all on inputs whose correct answer can be worked out by hand.

## Running it

`docs/RUNNING.md` has every mode, in the order to try them. The short
version: `rbe-cascade` needs nothing, `rbe-cascade --diagnose` settles the
data sources, `rbe-cascade --find-area` picks a study area, and
`rbe-cascade --city paris --bbox ...` runs the model on it.

`rbe-cascade --ui` does all four in one local page. It exists because the
command sequence above makes you spend ten minutes fetching and running
before you learn whether the cascade can activate on the area you picked,
and the answer is usually no. The UI answers that first, from two sliders,
with no network traffic — and where the answer is no, it names the setting
that would change it, having checked that it does. Every panel prints the
equivalent `rbe-cascade …` invocation, so the CLI stays the source of truth
and nothing in the interface is unreproducible.

## Running on Paris

`--city paris` pulls the Ville de Paris "Eclairage public" and
"Signalisation lumineuse tricolore" registers, Enedis HTA/BT substations and
IGN elevations, and builds the network from them. No credentials are needed;
all three sources are open. Records are cached under `data/cache/`.

Two things to know before reading any output from it.

**The dependency topology is inferred, not surveyed.** The open lighting
export does not say which cabinet each lamp is fed from — the City's
maintenance system holds `COD_ARMOIRE` and `COD_CABLE`, but those columns are
dropped on the way out. The pipeline therefore groups street furniture
spatially at the ~60-lamps-per-cabinet rate the Ville de Paris lighting CCTP
specifies, and marks every inferred dependency low-confidence so the Monte
Carlo bands show how much the result rests on the guess. A CADA request for
that one field would replace the inference; `--cabinet-assignments` is the
hook for it.

**This is a demonstration on real data, not a validation.** Validating a
cascade model means comparing predicted service loss against observed
service loss in a real flood, and that needs incident records — which lamps
were dark, which cameras dropped, on which date. No such structured record
is open for Paris, so the real asset geometry removes the "invented city"
objection and nothing more.

The Paris layers are ODbL. The code here is MIT and stays MIT, but any
database you derive from them — including the cache and the inferred
topology — inherits ODbL share-alike and needs attribution. See
[data/README.md](data/README.md). Nothing fetched is committed, for that
reason.

If you cannot reach the portals from where you are running this, download
the CSV or GeoJSON exports by hand and read them with
`rbe_cascade.paris.load_local`; everything downstream is identical.

---

## Relationship to the CWA

CWA 18284:2026, *RBE Assessment System: Climate Risk Evaluation at Building
and Neighbourhood scale*, was approved on 2026-10-26 and published in
November 2026 by CEN/WS SuPeRBE, where I was a contributor — I reviewed the
successive drafts and submitted formal comments through the CEN/CENELEC
commenting process.

**This repository is not an output of that workshop.** It is independent
work, written afterwards, proposing an extension the published document does
not contain and has not considered. Nothing here is endorsed by CEN,
CEN/CENELEC or the workshop. A CEN Workshop Agreement is also not a standard;
the document says so in its own front matter.

`src/rbe_cascade/method.py` and `normalise.py` implement the published
equations and add nothing to them. `network.py` and `hydrology.py` are the
extension. [ATTRIBUTION.md](ATTRIBUTION.md) draws the line precisely, and
[docs/METHOD_MAPPING.md](docs/METHOD_MAPPING.md) maps every function to the
clause it implements.

[docs/RELATED_WORK.md](docs/RELATED_WORK.md) sets the extension against
Hahmann and Kedrowski's UF-OKN ontology (COSIT 2024) — what was taken from
it, where this goes further, and what it still lacks.

---

## Why the extension fits without changing the method

§4.4.2 requires every indicator to be normalised to [0, 1]. §4.4.3.4
aggregates vulnerability indicators by weighted sum. A **probability of
service loss is already on [0, 1]**, so it is a legal vulnerability indicator
and drops into equation (6) unmodified.

That constraint drove the design. An extension that requires the method to be
rewritten is an extension nobody adopts; one that enters as an ordinary
indicator can be used by any contextualisation tomorrow.

The propagation is

```
P(i) = 1 − (1 − d(i)) · Π     (1 − P(j) · c(j,i) · k(j,i))
                     j ∈ up(i)
```

Asset *i* survives only if it survives direct damage **and** is not taken out
through any dependency, with each path discounted by its strength `c` and by
`k`, the confidence that the dependency exists at all. That last term matters:
in municipal asset registers, which lamp hangs off which cabinet is usually
inferred from proximity rather than surveyed.

---

## Three results

All figures are from the synthetic city: 330 assets across three Urban
Sectors, 345 dependencies, under a 62 mm / 6 h storm on ground at 0.82
saturation.

### 1. Dependency raises assessed risk, unevenly

![Sector comparison](outputs/sector_comparison.png)

Overall Risk Value rises **14.7%** (0.1522 → 0.1745) when the vulnerability
indicator accounts for dependency. Hazard and Exposure Values are identical
across the two runs, so the entire difference is attributable to cascade.

The distribution matters more than the total:

| Macro Category | As published | With cascade | Change |
|---|---|---|---|
| Energy | 0.0840 | 0.0840 | **0.0%** |
| Transport | 0.1467 | 0.1701 | +15.9% |
| ICT | 0.2258 | 0.2695 | +19.3% |
| — CCTV | 0.1353 | 0.2226 | **+64.5%** |

Energy does not move at all, and that is the correct answer rather than a
bug: substations and feeder cabinets sit at the roots of the dependency
graph, with nothing upstream to inherit failure from. The published method is
already right about them. CCTV moves most because each camera needs both
power and backhaul and fails if either is lost — a dependency pattern the
method cannot express.

![Network](outputs/network.png)

**13 assets outside the flood footprint** finish with a service-loss
probability above 0.25. They are dry and undamaged and out of service, and in
the published method they score zero, because equation (7) is a geometric
mean and their Exposure Value is zero.

### 2. The same storm is a different hazard on wet ground

![Antecedent moisture](outputs/antecedent.png)

Holding rainfall fixed at 62 mm and varying only antecedent soil moisture
from 0.10 to 0.95 moves the Overall Risk Value by a factor of **1.8**
(0.1031 → 0.1862), as runoff fraction rises from 0.27 to 0.65 and the
footprint grows from 33 to 60 assets.

The method already allows for this: equation (13) carries `EV_t`, `HV_t` and
`VV_t` at a reference time, and §4.7.2 states that exposure may change.
What it does not supply is a procedure for computing a time-varying Exposure
Value — §4.4.3.3.1 assesses exposure by counting units or surface-area
percentages, which is static. This supplies one, by making the SCS Curve
Number antecedent adjustment continuous and driving it from observed soil
moisture instead of a three-class lookup on the previous five days' rainfall.

There is an obvious objection — soil moisture conditions the *hazard*, not
exposure, since the asset does not move. §4.4.3.3 settles it: exposure
criteria describe elements "in places and settings **potentially affected by
the specified hazard**". The footprint grows, so exposure grows.

### 3. Cascade changes which interventions you pick

![Interventions](outputs/interventions.png)

Harden eight assets, chosen three ways, scored with the method's own
equations (14) and (18):

| Strategy | Response effectiveness | Residual risk | Service loss removed |
|---|---|---|---|
| Most likely to fail | 45.5% | 0.095 | 16.90 |
| Criticality, ranked | 56.9% | 0.075 | 21.47 |
| Criticality, greedy | **57.1%** | **0.075** | **22.00** |

"Most likely to fail" is the ranking available from independent assessment.
It picks the assets with the deepest water over them. "Criticality" ranks by
how much total service loss disappears when an asset is protected, which
needs the dependency graph and cannot be derived from independent Risk Values
at all.

Ranking by individual criticality and taking the top *k* is the obvious use of
the graph and it is not the right one: the effects overlap, so the best *k*
individually is not the best set of *k*. Greedy selection — pick, apply,
re-score, repeat — is the standard answer for a submodular objective and the
one implemented in `greedy_hardening_set`.

---

## Annex D B2.4, as specified

```bash
rbe-cascade --annex-d
```

![Annex D B2.4](outputs/annex_d_b2_4.png)

Everything above this section uses indicators of my own choosing. This one
does not. **B2.4 "Damage risk for road transport network"** is implemented
from CWA 18284:2026 Annex D, Table D.2 (Floods) — its four indicator codes,
criterion names, units, directions of performance and computation rules are
the published ones.

| Code | Criterion | Unit | Dir | Status |
|---|---|---|---|---|
| B2.4.v1 | Road Foundation Stability and Design | % | LIB | **Unavailable** — needs a condition survey |
| B2.4.v2 | Alternative Routes for Critical Connections | % | LIB | Computed |
| B2.4-e1 | Length of road transportation network | m/km² | LIB | Computed |
| B2.4-e2 | Elevation of Infrastructure | % | LIB | Computed |

**Why this one.** B2.4.v2 carries a `.v` code, so Annex D classifies it as
**vulnerability** — and it is computed by removing flooded segments from a
road graph and testing whether a critical connection survives within a
detour tolerance. That is a flood-conditioned network-topology property,
placed by the published method in the vulnerability term.

That settles an objection against the cascade extension that would otherwise
have to be argued: putting a topology property derived under a given flood
into `VV` is not a liberty taken here, it is what the CWA does in its own
reference indicators. `network.py` computes the same species of quantity
over a dependency graph instead of a road graph.

**What the figure shows.** B2.4.v2 steps rather than slopes. The largest
single step is **63.6 percentage points for a 0.5 m rise in flood level**,
which carries the Risk Value from 0.00 to 0.52. Connectivity has no
gradient: a network either keeps a route or loses it. Anything built on this
indicator needs a sweep over flood level, and a single design scenario will
land arbitrarily on one side of a cliff. Annex D says nothing about this.

**Three things in it are not from the CWA**, and the code says so wherever
they appear (`annex_d.DEVIATIONS`, printed on every run):

- Annex D's Benchmarks column is empty for B2.4. The benchmarks used are
  contextualisation choices under §5.2.7. The exposure curve in the figure
  flattens above 34.5 m purely because `B2.4-e2`'s critical benchmark is set
  at 33% — change that number and the shape changes.
- Table D.2 gives the code `B2.4-e1` to two different indicators. The
  duplicate is in the published text; the elevation one is reported here as
  `B2.4-e2`.
- The detour tolerance is given in minutes, and converting a detour length
  into minutes needs a speed, which Annex D does not supply. 25 km/h is used.

## The finding worth arguing about

Weighted-mean aggregation dilutes concentrated failure, and the method says so
itself. §4.4.3.8 warns that aggregation lets low values compensate for high
ones and that the Overall Risk Value may conceal critical conditions.

Here is that warning as a number. Between the first and third strategies
above, **service loss removed differs by 30%** (16.90 against 22.00) — but
the Overall Risk Value separates them by **11.6 percentage points** of
response effectiveness, and residual risk by 0.02. A decision made on the
aggregate alone would barely distinguish two interventions whose actual
effect on service differs substantially.

This is not fixed by a better indicator. The dilution is in equations (8)
through (10), and arguing for a different aggregation rule at Macro Category
level for networked sectors is a change to the method, not a contextualisation
choice. That is the harder claim and where the real research sits.

---

## Topology uncertainty

![Confidence](outputs/confidence.png)

The deterministic propagation folds confidence in as a multiplier, which
gives a point estimate and hides how much rests on topology nobody surveyed.
`propagate_with_confidence_bands` instead treats each dependency as present
or absent with probability `k` and propagates over sampled graphs.

Across the 30 most-affected assets the 5th–95th percentile band averages
**0.34 wide**, and reaches 0.99 for assets whose only dependency is inferred.
That is the honest answer to "what happens when the network is mostly
guesswork", and it argues for spending survey effort before modelling effort.

---

## Layout

```
src/rbe_cascade/
  normalise.py   §4.4.2  — equations (2), (3), Tables 1 and 2
  method.py      §4.4-4.7 — equations (4)-(23), the assessment hierarchy
  network.py     EXTENSION — dependency graph, propagation, greedy selection
  hydrology.py   EXTENSION — antecedent moisture, runoff, per-asset depth
  roads.py       ANNEX D — road connectivity, B2.4.v2 / B2.1.v4 / B2.4-e1 / B2.4-e2
  annex_d.py     ANNEX D — Key Risk Category B2.4 specification and assessment
  synthetic.py   the invented city
  paris.py       Ville de Paris open data: fetch, reproject, infer topology
  cities.py      city specs, two access protocols, topology honesty flags
  service_areas.py  Voronoi cabinet service areas; k-means seed placement
  attribution.py  why an asset is out: exact Shapley split over its causes
  receptors.py   places people use, and who loses service when they fail
  preflight.py   the activation criterion, pure: no network, no model run
  server.py      local UI routes; calls the same functions the CLI calls
  webui/         one page, one CDN dependency, pinned
  pipeline.py    assembles assessments, runs the three comparisons
  plotting.py    figures
tests/           386 tests
docs/            clause-by-clause mapping
outputs/         committed figures and tables
```

---

## Limitations

- **Everything is synthetic.** The city is invented. No figure here is a
  measurement, and each is labelled on the image itself.
- **The ponding model is a planar fill**, not hydraulic routing: no momentum,
  no drainage network, no time dimension. Adequate to show the Exposure Value
  moves with antecedent conditions; inadequate for operational use.
- **Dependency strengths are assumed, not calibrated.** Calibrating `c(j,i)`
  needs observed service-loss events, which are rare and poorly recorded.
  This is the binding constraint on doing the same thing with real data.
- **One Annex D Key Risk Category is implemented; the rest are not.** B2.4 is
  done from the published specification (see above). Annex D Table D.2 also
  defines B1 Buildings and B8 Health for floods, and Annexes C and E cover
  further sectors and the building scale. The cascade work in
  `network.py` remains an extension rather than a specified indicator.
- **B2.4.v1 is never computed.** Road foundation stability needs an
  engineering condition survey that no open dataset carries, so the
  Vulnerability Value for B2.4 rests on one of its two specified indicators.
  Every result reports that coverage.
- Risk Categories are equally weighted within each Macro Category. A real
  contextualisation (§5.2.9) would set weights from local priorities.
- Cascade is modelled as instantaneous. Restoration sequencing, crew
  availability and time-to-repair are all out of scope, and they are what
  turn a service-loss probability into an impact.

---

## Licence

MIT. See [LICENSE](LICENSE).
