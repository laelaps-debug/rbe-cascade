# Attribution

## What is not mine

The RBE Method is published in **CWA 18284:2026**, *RBE Assessment System:
Climate Risk Evaluation at Building and Neighbourhood scale*, developed and
approved by CEN/WS SuPeRBE, secretariat UNI Ente Italiano di Normazione,
approved 2026-10-26.

https://www.cencenelec.eu/media/CEN-CENELEC/CWAs/RI/2026/cwa18284_2026.pdf

Taken from that document and implemented here without alteration:

- the normalisation formulas, equations (2) and (3), and the capping rule
- the five-level qualitative rating scheme and the interpretation bands
  (Tables 1 and 2)
- Hazard, Exposure and Vulnerability Values as weighted sums, equations
  (4), (5), (6)
- the Risk Value as a weighted geometric mean of the three components,
  equation (7), with equal weights by default
- aggregation up the hierarchy, equations (8), (9), (10)
- cross-Issue aggregation, equations (11) and (12)
- time-indexed risk, equation (13)
- response effectiveness, equations (14) to (18)
- residual risk, equations (19) to (23)
- the assessment hierarchy of Issues, Macro Categories, Risk Categories,
  Criteria and Indicators (§4.3.2)
- the Urban Sector list used for the synthetic city's Macro Categories
  (§3.26)
- Annex D Table D.2, Key Risk Category B2.4 "Damage risk for road transport
  network": the indicator codes, criterion names, indicator definitions,
  units, directions of performance and computation rules, together with
  B2.1.v4 from the public-transit category. These are the CWA's indicators,
  not mine. The computational procedure for them -- the graph search, the
  detour tolerance, the handling of an unavailable indicator -- is mine,
  because Annex D specifies what to measure and not how to compute it.
  Departures from the published text are listed in `annex_d.DEVIATIONS`.

The RBE Method is itself an evolution of the SBE Method developed by iiSBE
International, and aligns with the IPCC AR5/AR6 risk concept and with
EN ISO 14090 and EN ISO 14091. Results incorporated in the CWA received
funding from the Interreg Central Europe programme under grant agreement
No CE0200768.

## My relationship to that document

I was a member of CEN/WS SuPeRBE and am listed among the contributors in the
foreword, as an Individual Professional. My contribution was reviewing the
successive draft versions circulated to the workshop and submitting formal
comments through the CEN/CENELEC commenting process. I did not author the
method.

**This repository is not an output of the workshop.** It was written after
the CWA was approved and published, and it proposes an extension the
document does not contain and did not consider. Nothing in it is endorsed by
CEN, by CEN/CENELEC or by the workshop, and nothing in it should be read as
a revision of the published text.

A CEN Workshop Agreement is also not a European Standard. The document's own
front matter states that it "can in no way be held as being an official
standard developed by CEN and its Members".

## What is mine

Written from scratch, and not present in the CWA in any form:

- **Cascade propagation** (`network.py`). The dependency graph, the
  fixed-point service-loss propagation, the treatment of topology confidence
  as an edge-presence probability with Monte Carlo bands, counterfactual
  criticality, and greedy submodular selection of a hardening set. The
  published method has no representation of dependency between exposed
  elements at any level.
- **Antecedent-conditioned exposure** (`hydrology.py`). Making the SCS Curve
  Number antecedent adjustment continuous and driving it from observed soil
  moisture rather than a three-class lookup on five-day antecedent rainfall;
  the per-asset depth and failure-probability model. The CWA provides for a
  time-varying Exposure Value in equation (13) but gives no procedure for
  computing one.
- The synthetic city (`synthetic.py`), the comparison harness
  (`pipeline.py`), the figures, the tests, and the finding about
  weighted-mean aggregation diluting concentrated failure.

The SCS Curve Number method and its AMC I/III conversions are standard
hydrology, from Chow, Maidment and Mays, *Applied Hydrology*; the
conditioning on continuous soil moisture is the part that is mine.

## Libraries

numpy, pandas, matplotlib and PyYAML, under their respective licences.

## Open data used by `paris.py`

- **Ville de Paris**, "Eclairage public" and "Signalisation lumineuse
  tricolore", opendata.paris.fr, under the **Open Database License (ODbL)**.
  Any database derived from these inherits ODbL share-alike and must carry
  attribution; see `data/README.md`. The code in this repository is MIT and
  is unaffected, because ODbL attaches to the data.
- **Enedis**, "Postes électriques (postes HTA/BT)" and LV line geometry,
  opendata.enedis.fr, under Licence Ouverte 2.0. Enedis states these are
  indicative, carry no accuracy guarantee, and must not substitute for a
  DT-DICT declaration.
- **IGN**, elevation service on data.geopf.fr (RGE ALTI / LiDAR HD), under
  Licence Ouverte 2.0.

The ~60-lamps-per-cabinet grouping rate used for topology inference is taken
from the Ville de Paris public lighting CCTP, which specifies that a supply
point feeds "environ 20 points lumineux pour un coffret, 60 points pour une
armoire".
