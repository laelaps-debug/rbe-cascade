# What Annex C enumerates and Annex D specifies

Annex C lists the Key Risk Categories of the RBE Assessment System. Annex D
gives reference criteria and indicators for them. The two do not cover the
same set, and the difference is where this repository's extension sits.

## Flood Key Risk Categories (Table C.2)

| Macro Category | Key Risk Categories | Criteria in Table D.2 |
|---|---|---|
| B1 Buildings | B1.1 Residential, B1.2 Public, B1.3 Commercial, B1.4 Industrial, B1.5 Historical and cultural | **B1.1 only** |
| B2 Transport | B2.1 Public transit, B2.2 Road network, B2.3 Rail, B2.5 Bicycle and pedestrian, B2.6 Water transport | **B2.1 and road transport only** |
| **B3 Energy** | **B3.9 Substations** | **none** |
| B4 Water | B4.1 Treatment plants, B4.2 Supply network, B4.3 Sewage, B4.4 Wastewater treatment | **none** |
| B5 Waste | B5.1 Collection infrastructure, B5.4 Landfills | **none** |
| B7 Environment and Biodiversity | B7.1 Green spaces, B7.2 Water bodies, B7.3 Street trees | **none** |
| B8 Health | B8.1 Population health, B8.2 Healthcare facilities | **B8.1 only** |
| B9 Emergency Services | B9.1 Civil protection, B9.2 Fire brigade, B9.4 Emergency medical | **B9.1 only** |
| B12 Economic Systems | B12.1 Economic assets | **none** |

Twenty-four flood Key Risk Categories are enumerated. Table D.2 supplies
criteria for four of them.

## The consequence for this repository

**B3.9 Substations is a recognised flood Key Risk Category with no reference
criteria.** So is the whole of B4 Water, including the supply network and the
sewage system. The networked infrastructure whose failure propagates is
enumerated by the method and left unspecified by it.

That is where `network.py` sits. The cascade indicator is not an extension
beside the method's scope — it is a candidate set of reference criteria for a
category the method already recognises and has not yet specified.

## An unresolved discrepancy, to verify against the PDF

Table C.2 names the road transport network **B2.2**. Table D.2's criteria for
the same thing are coded **B2.4** (B2.4.v1, B2.4.v2, B2.4-e1). Both readings
come from the published document and they disagree.

`annex_d.py` follows Table D.2, because that is where the criteria it
implements are printed. Anyone relying on the code should confirm which is
correct before quoting it.

## The CWA's current treatment of critical infrastructure under flood

There is one existing criterion, and it is worth reading before proposing
anything to replace it.

**B1.1.v2 Critical Infrastructure Protection**, under residential buildings.
Qualitative. It asks the assessor to identify critical facilities in the
neighbourhood — the description names electrical substations, water treatment
plants and hospitals — to judge each as physically protected against flood or
not, and to set the overall level by majority class.

So the published method's only treatment of substation protection under flood
is a binary judgement per facility, resolved by majority vote, scored on the
five-level qualitative scheme. It carries no notion of which facilities
depend on which, and a majority of protected facilities scores well even when
the unprotected minority is what everything else is fed from.

## Connectivity indicators specified without a procedure

Three Annex D indicators, in three different Key Risk Categories, all reduce
to removing flooded segments from a graph and running a shortest-path search.
None of them comes with a computational procedure.

| Code | Key Risk Category | Indicator | Unit | Dir |
|---|---|---|---|---|
| B2.4.v2 | Road transport network | Critical length with no alternative route during flooding | % | LIB |
| B2.1.v4 | Public transit infrastructure | Share with a viable alternative at acceptable extra travel time | % | HIB |
| B9.1.v5 | Civil protection service | Average travel time from inhabited centre to headquarters | minutes | LIB |

`roads.py` implements one search and serves all three.

B9.1.v5 is the one where the missing procedure bites hardest. Its assessment
methodology is a single line — average the travel times — and does not say
whether the network is the dry one or the flooded one. On the demonstration
grid the dry average is 12.1 minutes and barely moves with flood level,
because it is a property of the road layout. With flooded segments removed,
three of five districts become unreachable, so the average is not large but
undefined. The two readings are not variations on an answer; only one of them
is about floods.
