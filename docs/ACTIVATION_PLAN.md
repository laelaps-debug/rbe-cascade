# Activating the cascade on real Paris data

The cascade raises assessed risk 14.7% on the synthetic city and changes
nothing at all on Paris. A mechanism that only works on invented inputs is
not a demonstration. This is the plan to flip that, and the measurement it
rests on.

---

## 1. Diagnosis

### The activation condition

The propagation is

```
P(i) = 1 − (1 − d(i)) · Π (1 − P(j) · c(j,i) · κ(j,i))
```

`P(i)` differs from `d(i)` only when some upstream `j` has `P(j) > 0`. So:

> **The cascade activates if and only if at least one asset with something
> downstream of it is submerged.**

In the Paris network the only upstream assets are inferred feeder cabinets —
Enedis returned no substations, so the graph is two tiers deep. Therefore:
**the cascade activates iff at least one cabinet floods.**

A cabinet sits at the centroid of the assets it feeds, and its ground height
is sampled there. So everything reduces to one question: where does the
lowest cabinet land in the elevation distribution of the assets?

### The measurement

Assets scattered over a valley terrain, grouped by `infer_cabinets`, flood
level set to cover a given percentile of leaf elevations. Reported value is
the percentile at which the **lowest cabinet** sits. Median of 5 seeds.

| Street assets | 20 per cabinet | 40 per cabinet | 60 per cabinet |
|---:|---:|---:|---:|
| 200 | (10) 16.0% | (5) 33.0% | (4) 36.5% |
| 400 | (20) 13.0% | (10) 19.0% | **(7) 20.0%** |
| 800 | (40) 8.5% | (20) 10.8% | (14) 16.4% |
| 1600 | (80) 6.3% | (40) 8.7% | (27) 9.6% |
| 3200 | (160) 3.4% | (80) 6.1% | (54) 8.6% |
| 6400 | (320) 3.2% | (160) 4.8% | (107) 5.1% |

Parenthesised figure is the resulting cabinet count.

**The controlling variable is the number of cabinets, not density and not
area.** 400 assets spread over 4.8 km and over 2.0 km give identical results.
`infer_cabinets` sorts along a Hilbert curve, which is scale-invariant, so
the physical extent of a group never enters the computation. Only how many
groups there are.

### Why Paris is inert

| Dimension | Synthetic city | Paris run | Effect on activation |
|---|---|---|---|
| Upstream assets | 24 of 330 (3 substations, 3 comms, 18 cabinets) | 7 of 407 (cabinets only) | **Dominant.** Fewer sources, each higher up the distribution |
| Graph depth | 3 tiers | 2 tiers | Only cabinets can be sources; a substation failure cannot exist |
| Lowest cabinet percentile | cabinets co-located with their members, so a valley group is low throughout | ~20–30th percentile | **Dominant** |
| Flood extent | 54 of 330 = **16.4%** | 13 of 407 = **3.2%** | **Dominant.** Threshold is 5× lower |
| Group size | 60, spatially tight (σ ≈ 120 m) | 60, Hilbert-grouped across the whole bbox | Groups correspond to nothing physical |
| Leaves with 2 parents | CCTV (cabinet + comms) | none | Caps magnitude even once active |
| Edge confidence | 0.6–0.95 surveyed | 0.45 inferred | Caps leaf service loss at 0.45 |
| Thresholds | cabinet 0.25 m < lamp 0.55 m | same | Favourable; not the problem |

**Verdict: Paris is inert by a factor of about ten.** The lowest cabinet sits
near the 20th–30th percentile and the flood covers 3.2%. Two independent
shortfalls, both large:

- **S1 — too few cabinets.** 400 sampled assets at 60 per group gives 7
  cabinets. The minimum of 7 group-centroids is nowhere near the bottom of
  the distribution.
- **S2 — too little flood.** 3.2% of assets wet. Even 50 cabinets would not
  reliably reach below 3.2%.

A third shortfall does not block activation but caps what it is worth:

- **S3 — no depth, no redundancy.** Single-parent leaves at κ = 0.45 cap leaf
  service loss at 0.45 no matter what. The synthetic city's largest effect
  (CCTV, +64.5%) came from dual dependency, which Paris has none of.

### What the fixes buy

To activate we need `lowest cabinet percentile < flood percentile`.

| Lever | From | To | Lowest cabinet |
|---|---|---|---|
| Group at coffret scale, not armoire | 60 | 20 | 20.0% → 13.0% |
| Fetch all assets, not 200 | 400 | 1600 | 13.0% → 6.3% |
| Both | | | **6.3%** |
| Choose a low-lying study area | 3.2% flood | 15% flood | threshold 3.2% → **15%** |

Margin after both: lowest cabinet at ~6%, flood at ~15%. Comfortable.

The group-size change is free and well-founded: the Ville de Paris lighting
CCTP specifies *"environ 20 points lumineux pour un coffret, 60 points pour
une armoire"*. We used the armoire figure. A coffret is the finer
distribution unit and the better granularity for a cascade.

---

## 2. What we need to construct

Required artifacts, in dependency order.

| ID | Artifact | Spec | Req? |
|---|---|---|---|
| A1 | Study-area bounding box | ~0.5–1 km², chosen so ≥15% of street assets fall below a plausible design flood level | **Required** |
| A2 | Dense asset extract | ≥1600 street assets (lamps + signals) in A1, with id, kind, lon, lat | **Required** |
| A3 | Elevation per asset | IGN metres, IGN69, elevation spread ≥ 3 m across A2 | **Required** |
| A4 | Substations | Enedis HTA/BT points in A1, giving the graph a third tier | **Required** |
| A5 | Cabinet layer | `infer_cabinets` at 20 per group, elevation sampled at each centroid | **Required** |
| A6 | Design flood level | A level wetting ≥15% of A2, justified rather than tuned | **Required** |
| A7 | Dual-dependency assets | CCTV from data.gouv.fr, depending on cabinet **and** comms | Nice to have |
| A8 | TRI flood depths | Published 100–300 yr depth surfaces replacing the planar fill | Nice to have |
| A9 | Real cabinet topology | `COD_ARMOIRE` via CADA request, replacing A5 | Nice to have |

### Schemas

**A1** — `BoundingBox(lon_min, lat_min, lon_max, lat_max)`, WGS84.

**A2** — list of `Asset(id, kind, x=lon, y=lat, elevation=0.0, threshold_m, sector)`.
`kind ∈ {streetlight, traffic_signal}`. Ids unique per row, not per
`COD_OUVRAG` (several lamps share a support).

**A3** — `{"lon,lat": elevation_m}`, cached at `data/cache/elevations.json`.

**A4** — `Asset(kind="substation", threshold_m=0.45, sector="Energy")`.

**A5** — `Asset(kind="feeder_cabinet", threshold_m=0.25)` plus
`Dependency(cabinet, member, strength=1.0, confidence=0.45)`.

**A6** — a float in metres, in the same datum as A3.

---

## 3. How to construct it

### A1 — Study-area selection

Choosing the area is the step that decides whether any of this works, and it
must be done on elevation rather than by eye.

- **Source** — IGN elevation API, already wired as `paris.attach_elevations`.
- **Transform** — tile the current Seine-corridor bbox into a grid of
  candidate squares ~0.03° × 0.02°. For each, sample ~200 lamp positions,
  fetch their elevations, and record the 15th-percentile elevation and the
  interquartile spread. Rank candidates by lowest 15th percentile, rejecting
  any with spread < 3 m — a flat square cannot produce a graded flood under a
  planar fill, it floods all at once or not at all.
- **Output** — one bbox, plus the elevation distribution that justified it.
- **Acceptance check** — the chosen square has ≥3 m interquartile elevation
  spread, and its 15th-percentile elevation is at least 1.5 m below its
  median. Fails → widen the search or accept a larger area.
- **Cost** — about 20 candidate squares × 200 points = 4,000 elevation
  lookups, ~20 batched calls.
- **Unknown** — whether any square in central Paris has that relief. Paris
  intra-muros is not flat, but the Seine corridor specifically may be. **This
  must be measured before anything else is built**, because every later step
  depends on it and it is the step most likely to fail.

### A2 — Dense asset extract

- **Source** — `opendata.paris.fr`, `eclairage-public` and
  `signalisation-tricolore`.
- **Transform** — `fetch_records(dataset, bbox, max_records=None)`. Dropping
  the cap is the whole change. Note the Opendatasoft offset ceiling of
  10,000 records; a 1 km² square will not reach it, a larger one might, and
  the code already logs a warning when it does.
- **Output** — ≥1600 assets.
- **Acceptance check** — `len(assets) >= 1600`, every asset inside the bbox,
  all ids unique. If the square yields fewer than 1600, either enlarge it or
  reduce group size to 15 and re-read the table in §1 — the requirement is on
  *cabinet count*, not asset count, so 800 assets at 15 per group gives 53
  cabinets and works equally well.

### A3 — Elevations

- **Source** — `data.geopf.fr` elevation API.
- **Transform** — `attach_elevations`, batches of 200, cached.
- **Output** — elevation per asset; assets outside coverage dropped.
- **Acceptance check** — no value < −100 (the IGN no-data sentinel is already
  filtered); **elevation spread ≥ 3 m**; fewer than 2% of assets dropped.
- **Cost** — 1600 assets ≈ 8 calls.

### A4 — Substations

- **Source** — `opendata.enedis.fr`.
- **Transform** — run `rbe-cascade --diagnose` **first**. It probes the
  dataset filtered and unfiltered, resolves the geometry column from a live
  record, and searches the portal catalog when a dataset returns nothing. The
  zero-substation result was an `in_bbox` filter on a column that may not
  exist; `fetch_records` now resolves the column instead of assuming it.
- **Output** — substation assets, or a definite answer that Paris intra-muros
  is not covered by that layer.
- **Acceptance check** — `len(substations) > 0`, and the median
  cabinet-to-nearest-substation distance is under 800 m. A larger distance
  means the nearest-substation assignment is not credible and the edges
  should be dropped rather than kept at a flattering confidence.
- **Fallback if Enedis has no Paris coverage** — OpenStreetMap
  `power=substation` + `substation=minor_distribution` via Overpass. Lower
  completeness, and the confidence on those edges should reflect it.
- **Unknown** — whether Enedis publishes Paris intra-muros in this layer at
  all. Unresolved; `--diagnose` settles it in one run.

### A5 — Cabinet layer

- **Source** — A2 + A3.
- **Transform** — `infer_cabinets(street, lamps_per_cabinet=20,
  lon_scale=cos(lat), defer_elevation=True)`, then elevations sampled at each
  centroid in the same IGN pass as the leaves.
- **Output** — ~80 cabinets for 1600 assets, each with a real sampled ground
  height.
- **Acceptance check** — **the activation criterion itself**: the lowest
  cabinet's elevation must sit below the A6 flood level. Computable before
  running any model, and it is the single check that predicts the outcome.
- **Note** — group size 20 follows the CCTP coffret figure, not the armoire
  figure. Record the change in the README; it alters what the cabinets
  represent.

### A6 — Design flood level

- **Source (preferred)** — TRI "Métropole francilienne" depth surfaces,
  100–300 yr scenario, published under Licence Ouverte. That makes the hazard
  a published figure rather than my planar fill.
- **Source (fallback)** — `hydrology.flood_field` with rainfall raised until
  ≥15% of assets are wet, reported as a scenario and never as a return period.
- **Output** — one level in metres, same datum as A3.
- **Acceptance check** — `field.wet_mask.mean() >= 0.15`.
- **Honesty constraint** — if the level is reached by tuning rainfall upward
  until something floods, say so in the output. A flood chosen to make the
  mechanism fire is a demonstration of the mechanism, not of Paris's risk.
  The TRI route avoids this entirely and is worth the extra work for that
  reason alone.

### A7 — Dual-dependency assets (nice to have)

- **Source** — data.gouv.fr geocoded Paris CCTV, ~707 located points.
- **Transform** — each camera depends on its nearest cabinet (power) and
  nearest comms node (backhaul). Comms nodes are not published; co-site one
  per substation, as the synthetic city does.
- **Acceptance check** — cascade magnitude rises relative to A1–A6 alone.
- **Why it matters** — the synthetic city's largest single effect was CCTV at
  +64.5%, entirely because of dual dependency. Without it, single-parent
  leaves at κ = 0.45 cap leaf service loss at 0.45.

---

## 4. What we need

| Category | Item | Status | Blocking? |
|---|---|---|---|
| Data | `opendata.paris.fr` lighting + signals | Working, proven in your run | No |
| Data | `data.geopf.fr` elevations | Working, 400 fetched successfully | No |
| Data | `opendata.enedis.fr` substations | **Returned 0; unresolved** | Yes, for depth |
| Data | TRI flood depth surfaces | Not attempted; LO 2.0, on Géorisques / data.gouv.fr | No (fallback exists) |
| Data | Paris CCTV geocoded set | Not attempted | No |
| Data | `COD_ARMOIRE` | Withheld from the open export | No (inference stands in) |
| Access | Network reach to those three hosts | **You have it; this sandbox does not** | Yes |
| Access | CADA request to Ville de Paris | Not started | No |
| Tooling | Python ≥3.10, numpy, pandas, matplotlib, PyYAML | In `pyproject.toml` | No |
| Tooling | Overpass client, if Enedis fails | Not written | Only if A4 fails |
| Compute | ~12,000 IGN lookups, ~60 batched calls; model runs in seconds | Trivial | No |
| People | You, to run the fetches | — | Yes |
| People | A hydrologist, to review the TRI binding | Not engaged | No |

**The only hard blocker is network access**, and it is yours rather than
mine. Everything here runs on your machine with no credentials.

---

## 5. Activation test

### The check

Already implemented, and it is the acceptance criterion for the whole plan:

```python
result = compare(city, event)
assert result.cascade_diagnostic(city) is None
```

Expanded, three conditions, all falsifiable:

1. **Sources exist.** At least one asset with downstream dependents has
   `direct_loss > 0`. This is what `cascade_diagnostic` tests, and it is
   predictable before any model run from the A5 check.
2. **Risk moves.** `OVERALL absolute_change > 0.01` in `comparison.csv`.
3. **Cascade reaches beyond the water.** At least 10 assets outside the flood
   footprint with service-loss probability > 0.25. This is the claim the
   whole extension rests on — assets dry, undamaged and out of service — and
   the one a reader will check.

Run:

```bash
rbe-cascade --city paris --bbox <A1> --annex-d
```

### Predicting the outcome before the run

From §1, compute `lowest_cabinet_elevation` and compare against the A6 flood
level. If the cabinet is above the water, the run will be inert and no amount
of re-running changes it. That check costs nothing and should gate every
attempt.

### If it still does not activate

In order:

1. **Group smaller.** 15 or 10 per cabinet. Cheap, and the CCTP's coffret
   figure is approximate. Watch that cabinets do not become so numerous that
   each one serves a handful of lamps — past about 10 the object stops
   resembling a cabinet.
2. **Move the study area.** A1 produces a ranking, not a single answer; take
   the next candidate.
3. **Raise the design flood** — and say plainly that it was raised.
4. **Accept the negative result and report it.** If street-lighting plant in
   central Paris genuinely sits above the TRI 100-year depth, that is a
   finding about Paris, not a failure of the model. It would be worth
   writing up: it says the cascade mechanism matters where plant is low-lying
   and does not where it is not, which is a bound on the method's usefulness
   and more honest than hunting for a study area that cooperates.

A negative result is only publishable if the mechanism is known to work.
That is what the synthetic city is for, and why it stays in the repository
rather than being replaced.

### What cannot be validated

Stated plainly, because the plan is otherwise all acceptance checks:

- **Dependency strengths `c(j,i)`.** No open record of which lamps actually
  went dark in a flood exists for Paris. `c` remains assumed, and no step
  here changes that. It is the binding constraint on the whole approach.
- **Whether the inferred grouping resembles the real one.** Without
  `COD_ARMOIRE` there is nothing to compare against. The Monte Carlo bands
  express the uncertainty; they do not reduce it.
- **The planar fill against observed inundation.** Paris has no open
  inundation polygons. The TRI surfaces are modelled, not observed, so
  agreement with them tests consistency between two models rather than
  correctness of either.

Activation makes this a demonstration on real data. It does not make it a
validation, and nothing in this plan would.
