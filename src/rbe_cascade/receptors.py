"""Places people use, and who loses what when the network fails.

Until now every asset in this model served another asset. Street lights,
cabinets, substations, cameras: infrastructure serving infrastructure. The
Overall Risk Value was a statement about lamps.

That was never what CWA 18284:2026 asks for. The method assesses *exposed
elements* -- §3.11, the people, assets and systems present in hazard-prone
areas -- and a lamp is an exposed element only in the thin sense that it is
property. A school, a care home, a clinic is one in the sense the standard
means. Hahmann and Kedrowski (COSIT 2024) carry ~600 such features and
report the share of residences affected; without an equivalent this model
can compute a cascade and not say who it hurts, which is the difference
between an engineering curiosity and a risk assessment.

A receptor is an ordinary `Asset` with `receptor=True`. It needs no new type
and no special path: it floods, it depends, it propagates, it aggregates
into the CWA hierarchy exactly like anything else. What it adds is a second
reading of the same result -- not "how many assets are out" but "how many
places people go are out, and because of what".

## What this does not claim

**A receptor without service is not a receptor in harm.** A school with no
power at three in the morning in August is fine. What the model computes is
an *impact pathway*: service is lost at a place people use. Whether that
becomes harm depends on when it happens, how long it lasts, and what the
place was doing at the time, none of which is in this model. The reporting
says "loses service", never "is harmed", and the distinction is kept in the
wording on purpose.

**Unknown population is not zero.** `people=None` means nobody has told the
model how many are served. Treating that as zero makes it vanish from every
total while the total still looks exact. Every population figure reported
here is paired with its coverage, so a number resting on a fifth of the
receptors says so.

**Nothing here is weighted by importance.** A hospital matters more than a
hairdresser, but no defensible weighting exists in the CWA or in any of the
open data behind this, so none is invented. Receptors are counted, and
counted again by population where it is known. A city that has its own
criticality tiering can supply them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .network import ELECTRIC, WATER, Asset, AssetNetwork, PropagationResult

log = logging.getLogger(__name__)

# Urban Sectors for receptors, in the §3.26 sense. Separate from the
# infrastructure sectors so the CWA hierarchy keeps them apart: an Overall
# Risk Value that mixes "lamps" and "schools" into one Macro Category hides
# exactly the thing worth seeing.
SECTOR_EDUCATION = "Education"
SECTOR_HEALTH = "Health and Social Care"
SECTOR_PUBLIC = "Public Services"


@dataclass(frozen=True)
class ReceptorKind:
    """One class of place people use."""

    kind: str
    sector: str
    requires: frozenset[str]
    threshold_m: float
    """Water depth at which the building itself is out of service."""

    note: str = ""


#: Receptor classes this model understands. Thresholds are building-scale
#: rather than equipment-scale: a school is not disabled by two centimetres
#: of water the way a ground-mounted cabinet is, and using the cabinet
#: figure for a building would overstate direct damage everywhere.
#:
#: The electricity requirement is the one that carries the cascade. Water is
#: declared where loss of supply closes the place by regulation rather than
#: by inconvenience -- a school kitchen and a care home cannot operate
#: without running water, an office can.
RECEPTOR_KINDS: dict[str, ReceptorKind] = {
    "school": ReceptorKind(
        "school", SECTOR_EDUCATION, frozenset({ELECTRIC, WATER}), 0.30,
        "also an emergency shelter in most municipal plans, which is why "
        "the paper selects them",
    ),
    "childcare": ReceptorKind(
        "childcare", SECTOR_EDUCATION, frozenset({ELECTRIC, WATER}), 0.30,
        "crèches; lowest tolerance for loss of supply of any receptor here",
    ),
    "care_home": ReceptorKind(
        "care_home", SECTOR_HEALTH, frozenset({ELECTRIC, WATER}), 0.30,
        "residents cannot be moved quickly; loss of power is not an "
        "inconvenience",
    ),
    "clinic": ReceptorKind(
        "clinic", SECTOR_HEALTH, frozenset({ELECTRIC, WATER}), 0.30,
    ),
    "hospital": ReceptorKind(
        "hospital", SECTOR_HEALTH, frozenset({ELECTRIC, WATER}), 0.40,
        "usually has standby generation, which this model does not "
        "represent -- see the redundancy gap in docs/RELATED_WORK.md",
    ),
    "emergency_shelter": ReceptorKind(
        "emergency_shelter", SECTOR_PUBLIC, frozenset({ELECTRIC}), 0.30,
        "the one receptor whose failure is worst precisely when the hazard "
        "is worst",
    ),
    "residence": ReceptorKind(
        "residence", SECTOR_PUBLIC, frozenset({ELECTRIC}), 0.30,
    ),
}


#: Ville de Paris datasets that would supply receptors, by keyword rather
#: than by identifier.
#:
#: UNVERIFIED, and deliberately not hardcoded. The Enedis substation query
#: returned zero rows against a guessed field name and that read as "no
#: substations in this area" for a week. Guessing a dataset identifier fails
#: the same silent way. These are search terms for `paris.search_catalog`,
#: which returns the real identifier and the record count together, so a
#: miss looks like a miss.
RECEPTOR_SEARCH_TERMS: dict[str, tuple[str, ...]] = {
    "school": ("etablissements scolaires", "ecoles", "colleges", "lycees"),
    "childcare": ("creches", "etablissements petite enfance", "haltes garderies"),
    "care_home": ("ehpad", "etablissements personnes agees", "residences autonomie"),
    "clinic": ("centres de sante", "dispensaires"),
    "hospital": ("hopitaux", "etablissements hospitaliers"),
    "emergency_shelter": ("equipements", "gymnases", "centres d accueil"),
}


def records_to_receptors(
    records: list[dict],
    kind: str,
    bbox=None,
    people_field: str | None = None,
    id_field: str | None = None,
) -> list[Asset]:
    """Convert portal rows into receptor assets.

    Args:
        records: Rows as `paris.fetch_records` or `load_local` returns them.
        kind: One of `RECEPTOR_KINDS`.
        people_field: Column holding a capacity or headcount, if the dataset
            has one. Left unset, every receptor carries `people=None`, which
            the reporting treats as unknown rather than zero.
        id_field: Column holding a stable identifier, if there is one.

    Returns:
        Receptor assets with elevation 0.0, to be filled by
        `paris.attach_elevations` exactly like any other asset.
    """
    from .paris import _coerce_point, _first

    spec = RECEPTOR_KINDS.get(kind)
    if spec is None:
        raise ValueError(
            f"unknown receptor kind {kind!r}; known: {sorted(RECEPTOR_KINDS)}"
        )

    out: list[Asset] = []
    skipped = 0
    for i, record in enumerate(records):
        point = _coerce_point(record)
        if point is None:
            skipped += 1
            continue
        lon, lat = point
        if bbox is not None and not bbox.contains(lon, lat):
            continue

        people = None
        if people_field:
            raw = _first(record, people_field)
            try:
                people = float(raw) if raw not in (None, "") else None
            except (TypeError, ValueError):
                people = None

        ident = (
            _first(record, id_field) if id_field
            else _first(record, "identifiant", "id", "objectid",
                        default=f"row{i}")
        )
        out.append(Asset(
            id=f"{kind}-{ident}-{i}",
            kind=kind,
            x=lon, y=lat, elevation=0.0,
            threshold_m=spec.threshold_m,
            sector=spec.sector,
            requires=spec.requires,
            receptor=True,
            people=people,
        ))
    if skipped:
        log.warning("%d %s rows had no usable geometry", skipped, kind)
    return out


def connect_receptors(
    receptors: list[Asset],
    suppliers: list[Asset],
    service_type: str = ELECTRIC,
    confidence: float = 0.45,
    strength: float = 1.0,
    lon_scale: float = 1.0,
):
    """Attach each receptor to its nearest supplier of a service.

    Nearest-supplier, the same Voronoi assumption `service_areas` uses for
    lamps and for the same reason: feed each point from the nearest source,
    because cable costs money. It is inference, and the confidence says so.

    Only receptors that actually require the service are connected, so a
    receptor needing water gains no electrical dependency it does not have.
    """
    from .network import Dependency

    if not receptors or not suppliers:
        return []
    sx = np.array([s.x for s in suppliers]) * lon_scale
    sy = np.array([s.y for s in suppliers])

    deps = []
    for receptor in receptors:
        if receptor.requires and service_type not in receptor.requires:
            continue
        d2 = (sx - receptor.x * lon_scale) ** 2 + (sy - receptor.y) ** 2
        nearest = suppliers[int(np.argmin(d2))]
        deps.append(Dependency(
            nearest.id, receptor.id, strength=strength,
            confidence=confidence, service_type=service_type,
        ))
    return deps


def impact_summary(
    network: AssetNetwork, result: PropagationResult
) -> dict:
    """Who loses service, as against how many assets fail.

    Expected counts, not certainties: a receptor with a 0.4 probability of
    losing service contributes 0.4 to the expected count. That is the right
    summary of a probabilistic result and it is why the numbers are not
    integers.
    """
    receptors = [
        (i, a) for i, a in enumerate(network.assets) if a.receptor
    ]
    if not receptors:
        return {
            "n_receptors": 0,
            "note": (
                "no receptors in this network: the result is about "
                "infrastructure only, and says nothing about who is affected"
            ),
        }

    p = result.service_loss
    direct = result.direct_loss

    by_kind: dict[str, dict] = {}
    for i, asset in receptors:
        entry = by_kind.setdefault(asset.kind, {
            "kind": asset.kind, "sector": asset.sector, "n": 0,
            "expected_losing_service": 0.0,
            "expected_from_cascade": 0.0,
            "people_known": 0, "people_total": 0.0,
            "expected_people_affected": 0.0,
            # Split the expected loss by whether a headcount exists, so a
            # people figure is never reported against receptors that have
            # none. A zero there means "nobody affected"; the truth is
            # "the affected ones are not counted", and those are opposite.
            "expected_loss_with_population": 0.0,
            "expected_loss_without_population": 0.0,
        })
        entry["n"] += 1
        entry["expected_losing_service"] += float(p[i])
        entry["expected_from_cascade"] += float(p[i] - direct[i])
        if asset.people is not None:
            entry["people_known"] += 1
            entry["people_total"] += asset.people
            entry["expected_people_affected"] += asset.people * float(p[i])
            entry["expected_loss_with_population"] += float(p[i])
        else:
            entry["expected_loss_without_population"] += float(p[i])

    n_total = len(receptors)
    expected = sum(float(p[i]) for i, _ in receptors)
    known = sum(1 for _, a in receptors if a.people is not None)

    # Coverage over the receptors that actually lose service, which is the
    # coverage that bears on the people figure. Coverage of the whole
    # register says nothing about whether the ones that failed are counted.
    loss_counted = sum(
        float(p[i]) for i, a in receptors if a.people is not None
    )
    loss_uncounted = sum(
        float(p[i]) for i, a in receptors if a.people is None
    )
    people_affected = sum(
        a.people * float(p[i]) for i, a in receptors if a.people is not None
    )

    return {
        "n_receptors": n_total,
        "expected_losing_service": expected,
        "share_losing_service": expected / n_total,
        "expected_from_cascade": sum(
            float(p[i] - direct[i]) for i, _ in receptors
        ),
        "population_coverage": known / n_total,
        "n_with_population": known,
        "expected_people_affected": (
            people_affected if loss_counted > 1e-9 else None
        ),
        "affected_coverage": (
            loss_counted / (loss_counted + loss_uncounted)
            if (loss_counted + loss_uncounted) > 1e-9 else 0.0
        ),
        "expected_loss_uncounted": loss_uncounted,
        "by_kind": sorted(
            by_kind.values(),
            key=lambda e: e["expected_losing_service"], reverse=True,
        ),
        "caveat": (
            "Loss of service at a place people use is an impact pathway, "
            "not an impact. Whether it becomes harm depends on time of day, "
            "duration and what the place was doing, none of which is "
            "modelled here."
        ),
    }


def who_is_affected_by(
    network: AssetNetwork,
    result: PropagationResult,
    root_id: str,
    attribution=None,
    min_share: float = 0.01,
) -> dict:
    """Which places people use lose service because of one flooded asset.

    The combination the rest of the stack was built for. Attribution says
    which share of each asset's failure traces back to a given root; this
    reads that off for the receptors only, so a cabinet stops being "ten
    assets lost" and becomes "two schools and a care home in the dark".

    Returns:
        The receptors affected, ranked by how much of their failure this
        root accounts for, with the expected totals.
    """
    from . import attribution as attribution_module

    att = (attribution if attribution is not None
           else attribution_module.attribute(network, result))

    affected = []
    for i, asset in enumerate(network.assets):
        if not asset.receptor or result.service_loss[i] <= 0.0:
            continue
        explanation = attribution_module.explain(
            network, result, asset.id, att, min_share=min_share
        )
        for cause in explanation.causes:
            if cause.asset_id == root_id and cause.is_root:
                affected.append({
                    "receptor": asset.id,
                    "kind": asset.kind,
                    "sector": asset.sector,
                    "people": asset.people,
                    "service_loss": float(result.service_loss[i]),
                    "share_from_this_root": cause.share,
                    "expected_loss_from_this_root": cause.amount,
                })
                break

    affected.sort(key=lambda r: -r["expected_loss_from_this_root"])
    known = [r for r in affected if r["people"] is not None]
    return {
        "root": root_id,
        "n_receptors_affected": len(affected),
        "expected_receptors_lost": sum(
            r["expected_loss_from_this_root"] for r in affected
        ),
        "expected_people_affected": (
            sum(r["people"] * r["expected_loss_from_this_root"] for r in known)
            if known else None
        ),
        "population_coverage": len(known) / len(affected) if affected else 0.0,
        "receptors": affected,
    }


def impact_text(summary: dict, limit: int = 6) -> str:
    """The impact summary as readable lines."""
    if not summary.get("n_receptors"):
        return summary.get("note", "no receptors")

    lines = [
        f"{summary['expected_losing_service']:.1f} of "
        f"{summary['n_receptors']} places people use lose service "
        f"({summary['share_losing_service']:.0%}), of which "
        f"{summary['expected_from_cascade']:.1f} through dependency rather "
        f"than flooding directly.",
    ]
    for entry in summary["by_kind"][:limit]:
        # A people figure is printed only where the receptors that actually
        # lose service are ones with a headcount. Printing 0 because the
        # affected ones happen to be uncounted says "nobody affected", which
        # is the opposite of what the data supports.
        if entry["expected_loss_with_population"] > 0.05:
            people = f", {entry['expected_people_affected']:>8.0f} people"
        elif entry["expected_losing_service"] > 0.05:
            people = ", headcount unknown for those affected"
        else:
            people = ""
        lines.append(
            f"  {entry['kind']:<18} {entry['expected_losing_service']:>6.1f} "
            f"of {entry['n']:<4} expected to lose service" + people
        )

    if summary["expected_people_affected"] is not None:
        lines.append(
            f"  {summary['expected_people_affected']:.0f} people affected in "
            f"expectation. That covers "
            f"{summary['affected_coverage']:.0%} of the expected loss; the "
            f"remaining {summary['expected_loss_uncounted']:.1f} receptors "
            f"carry no headcount, so this is a floor, not a total."
        )
    elif summary["expected_losing_service"] > 0.05:
        lines.append(
            "  None of the receptors losing service carries a headcount, so "
            "the count is of places and not of people. This is not a "
            "statement that nobody is affected."
        )
    return "\n".join(lines)
