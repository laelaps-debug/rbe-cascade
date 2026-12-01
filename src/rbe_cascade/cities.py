"""Cities as declarative specifications, with two access protocols.

Paris was wired directly to Opendatasoft. Supporting a second city is not a
matter of changing a URL: French municipalities publish street-lighting data
on at least three different platforms with three different query languages.
So a city becomes a declaration -- which layers, on which protocol, with
which field names -- and the protocol clients are shared.

The reason to bother is not breadth. **Paris withholds the field that says
which cabinet feeds which lamp**, so its dependency graph has to be inferred.
Other publishers do not withhold it. Choosing a city that publishes its
cabinets replaces the inference with the real topology and collapses the
confidence bands, which is worth more than any amount of modelling work on
Paris.

Each `CitySpec` therefore carries two honesty flags, and the UI shows both:

- `topology`: whether cabinet-to-lamp assignment is published, derivable from
  a field on the lamps, or has to be inferred.
- `verified`: whether these specific endpoints and field names have been
  confirmed against the live service. Paris is verified -- it has been run.
  Anything else in here is a protocol implementation against documented
  endpoints, which is not the same thing as a tested binding.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import Enum

log = logging.getLogger(__name__)

REQUEST_TIMEOUT = 60


class Protocol(str, Enum):
    """How a publisher's API is queried."""

    OPENDATASOFT = "opendatasoft"
    OGC_FEATURES = "ogc_api_features"


class Topology(str, Enum):
    """Where the cabinet-to-lamp assignment comes from, if anywhere."""

    PUBLISHED = "published"
    """Cabinets are their own layer, or lamps carry a cabinet reference."""

    FIELD_ON_LAMPS = "field_on_lamps"
    """A field such as CNIG EclExt `code_armoi` names the cabinet."""

    INFERRED = "inferred"
    """Nothing published. Grouped by spatial proximity; bands stay wide."""


@dataclass(frozen=True)
class Layer:
    """One dataset to fetch from a city's portal."""

    role: str
    """What the model does with it: lamps, signals, cabinets, substations."""

    dataset: str
    """The publisher's identifier for it."""

    title: str
    licence: str
    geo_field: str | None = None
    """Geometry column for a bounding-box filter. None means resolve it."""

    cabinet_field: str | None = None
    """Field naming the supplying cabinet, where the publisher provides one."""

    verified: bool = False
    """Confirmed against the live service, as opposed to taken from docs."""


@dataclass(frozen=True)
class CitySpec:
    """Everything needed to build a network for one city."""

    key: str
    name: str
    protocol: Protocol
    base_url: str
    bbox: tuple[float, float, float, float]
    layers: tuple[Layer, ...]
    topology: Topology
    verified: bool
    notes: str = ""
    attribution: str = ""

    def layer(self, role: str) -> Layer | None:
        for item in self.layers:
            if item.role == role:
                return item
        return None

    def capability(self) -> dict:
        """What this city can and cannot support, for the picker."""
        return {
            "key": self.key,
            "name": self.name,
            "protocol": self.protocol.value,
            "topology": self.topology.value,
            "verified": self.verified,
            "roles": sorted({item.role for item in self.layers}),
            "licences": sorted({item.licence for item in self.layers}),
            "bbox": list(self.bbox),
            "notes": self.notes,
        }


PARIS = CitySpec(
    key="paris",
    name="Paris",
    protocol=Protocol.OPENDATASOFT,
    base_url="https://opendata.paris.fr/api/explore/v2.1/catalog/datasets",
    bbox=(2.3400, 48.8300, 2.4050, 48.8600),
    layers=(
        Layer(
            role="lamps", dataset="eclairage-public",
            title="Eclairage public", licence="ODbL",
            geo_field="geo_point_2d", verified=True,
        ),
        Layer(
            role="signals", dataset="signalisation-tricolore",
            title="Signalisation lumineuse tricolore", licence="ODbL",
            geo_field="geo_point_2d", verified=True,
        ),
    ),
    topology=Topology.INFERRED,
    verified=True,
    notes=(
        "The maintenance system holds COD_ARMOIRE and COD_CABLE; the open "
        "export drops both, so cabinet topology is inferred. A CADA request "
        "for that one field would replace the inference."
    ),
    attribution=(
        "Contains data from the Ville de Paris, used under the Open Database "
        "License (ODbL). Derived databases inherit share-alike."
    ),
)

GRAND_LYON = CitySpec(
    key="grand-lyon",
    name="Grand Lyon",
    protocol=Protocol.OGC_FEATURES,
    base_url="https://data.grandlyon.com/geoserver/ogc/features/v1",
    bbox=(4.7500, 45.7000, 4.9500, 45.8000),
    layers=(
        Layer(
            role="lamps",
            dataset="metropole-de-lyon:nig_eclairage_public.nigeplampadaire",
            title="Éclairage public — points lumineux",
            licence="Licence Ouverte 2.0",
            verified=False,
        ),
    ),
    topology=Topology.FIELD_ON_LAMPS,
    verified=False,
    notes=(
        "UNVERIFIED BINDING. The OGC API Features protocol and host are from "
        "Grand Lyon's published documentation; the collection identifier and "
        "field names are not confirmed. Run the collection discovery first — "
        "it lists what actually exists and is the only way to settle this "
        "without guessing, which is how the Enedis substation query came "
        "back empty."
    ),
    attribution="Contains Grand Lyon open data under Licence Ouverte 2.0.",
)

#: Cabinets published as their own layer, which is the capability worth
#: having. Brest Métropole's RES_LUM_EclairageArmoires is a point layer of
#: control cabinets under Licence Ouverte 2.0, distributed through
#: data.gouv.fr as shapefile, WFS and ArcGIS rather than as a JSON API — so
#: it needs a file route rather than the clients here, and is recorded as a
#: target rather than implemented.
PUBLISHED_CABINET_SOURCES: tuple[dict[str, str], ...] = (
    {
        "publisher": "Brest Métropole",
        "layer": "RES_LUM_EclairageArmoires",
        "title": "Eclairage public - armoires de commande",
        "licence": "Licence Ouverte 2.0",
        "formats": "shapefile, WFS, WMS, ArcGIS",
        "route": "data.gouv.fr resources — needs a shapefile or WFS reader",
        "why": (
            "Cabinets as a first-class point layer. This is the field Paris "
            "withholds, published outright."
        ),
    },
    {
        "publisher": "SIGERLy (Lyon area)",
        "layer": "armoires-de-distribution-electrique-dediees-a-l-eclairage-public",
        "title": "Armoires de distribution électrique dédiées à l'éclairage public",
        "licence": "see dataset page",
        "formats": "data.gouv.fr resources",
        "route": "unconfirmed",
        "why": "Cabinets published separately from the lamps.",
    },
)

CITIES: dict[str, CitySpec] = {c.key: c for c in (PARIS, GRAND_LYON)}


def get_city(key: str) -> CitySpec:
    try:
        return CITIES[key]
    except KeyError:
        raise ValueError(
            f"unknown city {key!r}; known: {sorted(CITIES)}"
        ) from None


# --------------------------------------------------------------------------
# Protocol clients
# --------------------------------------------------------------------------


def _get_json(url: str) -> dict:
    host = urllib.parse.urlparse(url).netloc
    log.debug("GET %s", url)
    try:
        request = urllib.request.Request(
            url, headers={"User-Agent": "rbe-cascade/0.1 (research)"}
        )
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{host} returned HTTP {exc.code}") from exc
    except Exception as exc:  # noqa: BLE001 — re-raised with the host named
        raise RuntimeError(f"could not reach {host}: {exc}") from exc


def fetch_layer(
    city: CitySpec,
    role: str,
    bbox: tuple[float, float, float, float] | None = None,
    limit: int | None = None,
    cache_dir=None,
) -> list[dict]:
    """Fetch one role's records from a city, whichever protocol it uses.

    Returns records in a single shape regardless of protocol: a flat dict of
    properties, with geometry under `geo_shape` so that `paris._coerce_point`
    can read it. Normalising here means nothing downstream has to know which
    platform the city publishes on.

    This is the only route to a city's data. Calling the Opendatasoft client
    directly works for Paris and silently sends a Paris dataset identifier to
    a different publisher's host for anyone else, which is how a second city
    becomes a confusing empty result rather than a clear unsupported one.
    """
    layer = city.layer(role)
    if layer is None:
        raise ValueError(
            f"{city.name} has no {role!r} layer; it declares "
            f"{sorted({item.role for item in city.layers})}"
        )

    if city.protocol is Protocol.OPENDATASOFT:
        from .paris import BoundingBox, fetch_records

        box = BoundingBox(*bbox) if bbox else BoundingBox(*city.bbox)
        return fetch_records(
            layer.dataset, box, base=city.base_url, max_records=limit,
            cache_dir=cache_dir, geo_field=layer.geo_field,
        )

    if city.protocol is Protocol.OGC_FEATURES:
        return _fetch_ogc_features(city, layer, bbox or city.bbox, limit)

    raise ValueError(f"unsupported protocol {city.protocol}")


def _fetch_ogc_features(
    city: CitySpec, layer: Layer, bbox, limit: int | None
) -> list[dict]:
    """OGC API Features, as Grand Lyon serves it.

    The spec's own pagination is followed by the `next` link rather than by
    computing offsets, because a server may cap `limit` below what was asked
    for and silently return less.
    """
    params = {
        "f": "application/json",
        "limit": str(min(limit or 1000, 1000)),
        "bbox": ",".join(f"{v:.6f}" for v in bbox),
    }
    url = (
        f"{city.base_url}/collections/{urllib.parse.quote(layer.dataset)}"
        f"/items?" + urllib.parse.urlencode(params)
    )

    records: list[dict] = []
    while url:
        payload = _get_json(url)
        for feature in payload.get("features", []):
            record = dict(feature.get("properties") or {})
            geometry = feature.get("geometry")
            if geometry:
                record["geo_shape"] = {"geometry": geometry}
            records.append(record)
        if limit is not None and len(records) >= limit:
            return records[:limit]
        url = next(
            (
                link.get("href") for link in payload.get("links", [])
                if link.get("rel") == "next"
            ),
            None,
        )
    return records


def discover_collections(city: CitySpec, keyword: str = "") -> list[dict]:
    """List what a city's OGC API Features service actually serves.

    The answer to an unverified binding. Rather than guessing a collection
    identifier and reading an empty result as "no assets here", ask the
    service what it has and match on the title.
    """
    if city.protocol is not Protocol.OGC_FEATURES:
        raise ValueError(
            f"{city.name} uses {city.protocol.value}; use the catalog search "
            f"in paris.search_catalog instead"
        )
    payload = _get_json(f"{city.base_url}/collections?f=application/json")
    out = []
    for collection in payload.get("collections", []):
        title = collection.get("title") or ""
        ident = collection.get("id") or ""
        if keyword and keyword.lower() not in f"{title} {ident}".lower():
            continue
        out.append({"id": ident, "title": title,
                    "description": collection.get("description", "")})
    return out


def capability_table() -> list[dict]:
    """Per-city capability, for the picker.

    Verified bindings first, then better topology within that. The ordering
    decides the UI's default selection, and defaulting to an unverified
    binding because its topology story is nicer would hand someone a city
    whose endpoints have never returned a row. Published topology is worth
    more than inferred, but only once the binding is known to work; until
    then it is a lead, not a capability.
    """
    rank = {Topology.PUBLISHED: 0, Topology.FIELD_ON_LAMPS: 1,
            Topology.INFERRED: 2}
    rows = [city.capability() for city in CITIES.values()]
    rows.sort(key=lambda r: (not r["verified"], rank[Topology(r["topology"])]))
    return rows
