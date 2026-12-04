"""Paris open data as model input.

Replaces the invented city of `synthetic.py` with the real one. What changes
is only where the assets come from; the method, the propagation and the
hydrology are untouched, which is the point -- if the extension needed
different code for real data it would not be an extension of anything.

Sources, all open:

- Ville de Paris, "Eclairage public" (opendata.paris.fr, ODbL): one row per
  lamp, with an identifier, a support type, a lamp model and a position.
- Ville de Paris, "Signalisation lumineuse tricolore" (ODbL): traffic signal
  hardware on the same GMAO schema.
- IGN, elevation API on data.geopf.fr (Licence Ouverte): ground height per
  coordinate, from the RGE ALTI / LiDAR HD surface.

LICENCE, which matters here. The Paris layers are ODbL, and ODbL carries a
share-alike obligation on derived databases. The code in this repository is
MIT and stays MIT; any database built from these sources, including the
cached extracts and the inferred cabinet topology, is a derived database and
must be redistributed under ODbL with attribution to the Ville de Paris. That
is why nothing fetched here is committed to the repository: see
data/README.md. Do not publish an extract without the attribution.

THE MISSING FIELD. The open export does not carry the cabinet each lamp is
fed from. The City's own maintenance system holds it -- the internal schema
documents COD_ARMOIRE and COD_CABLE -- but those columns are dropped on the
way out. Without them the dependency graph has to be inferred, which is what
`infer_cabinets` does and what the confidence machinery exists to express.
A CADA request to the Ville de Paris for that one field would replace the
inference with the real thing, and `load_cabinet_assignments` is the hook for
it when it arrives.
"""

from __future__ import annotations

import json
import logging
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .network import ELECTRIC, Asset, AssetNetwork, Dependency
from .synthetic import (
    FAILURE_THRESHOLD_M,
    SECTOR_ENERGY,
    SECTOR_ICT,
    SECTOR_OF,
    SECTOR_TRANSPORT,
)

log = logging.getLogger(__name__)

PARIS_API = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets"
IGN_ELEVATION_API = "https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json"
ENEDIS_API = "https://opendata.enedis.fr/api/explore/v2.1/catalog/datasets"

LIGHTING_DATASET = "eclairage-public"
SIGNALS_DATASET = "signalisation-tricolore"
SUBSTATION_DATASET = "poste-electrique"

# Opendatasoft caps a page at 100 records on the v2.1 records endpoint and
# refuses offsets beyond 10000, so anything larger is pulled through the
# exports endpoint instead.
PAGE_LIMIT = 100
OFFSET_CEILING = 10_000

# Ville de Paris lighting CCTP: a supply point feeds "environ 20 points
# lumineux pour un coffret, 60 points pour une armoire". 60 is the figure
# used for cabinet inference, and it is a specification target rather than a
# measurement, so treat it as a prior and not a constraint.
LAMPS_PER_CABINET = 60

# Confidence assigned to an inferred lamp-to-cabinet dependency. Low on
# purpose: the grouping comes from street geometry, not from a survey, and
# the Monte Carlo bands should show how much the result rests on it.
INFERRED_CONFIDENCE = 0.45
SURVEYED_CONFIDENCE = 0.92


@dataclass(frozen=True)
class BoundingBox:
    """Study area in WGS84 degrees."""

    lon_min: float
    lat_min: float
    lon_max: float
    lat_max: float

    def as_odsql(self, field: str = "geo_point_2d") -> str:
        """Opendatasoft geofilter clause for this box."""
        return (
            f"in_bbox({field}, {self.lat_min}, {self.lon_min}, "
            f"{self.lat_max}, {self.lon_max})"
        )

    def contains(self, lon: float, lat: float) -> bool:
        return (
            self.lon_min <= lon <= self.lon_max
            and self.lat_min <= lat <= self.lat_max
        )


#: Default study area: the Seine corridor through the 12th, 13th and part of
#: the 4th and 5th arrondissements. Chosen because it is low-lying, it is
#: inside the TRI "Métropole francilienne" flood mapping, and it is small
#: enough to pull and model in minutes rather than hours.
SEINE_CORRIDOR = BoundingBox(
    lon_min=2.3400, lat_min=48.8300, lon_max=2.4050, lat_max=48.8600
)


#: Names Opendatasoft portals use for a point geometry column, in the order
#: worth trying. The convention is `geo_point_2d`, but it is a convention and
#: not a rule -- Enedis and several others differ, and an `in_bbox` filter on
#: a column that is not there returns an empty result set rather than an
#: error, which looks exactly like an area with no assets in it.
GEO_FIELD_CANDIDATES = (
    "geo_point_2d",
    "geo_point",
    "geo_shape",
    "geom_x_y",
    "coordonnees",
    "position",
    "geolocalisation",
)


def search_catalog(base: str, query: str, limit: int = 12) -> list[dict]:
    """Find datasets on an Opendatasoft portal by free text.

    Dataset identifiers are not always the slug in the portal's own URL, and
    guessing one wastes a round trip for no diagnostic value. Asking the
    catalog gives the real identifier and the record count together.
    """
    url = f"{base}?" + urllib.parse.urlencode(
        {"where": f'search(dataset_id, "{query}") or search(title, "{query}")',
         "limit": limit}
    )
    payload = _get_json(url)
    out = []
    for entry in payload.get("results", []):
        meta = entry.get("metas", {}).get("default", {})
        out.append({
            "dataset_id": entry.get("dataset_id"),
            "title": meta.get("title"),
            "records": meta.get("records_count"),
        })
    return out


def resolve_geo_field(dataset: str, base: str = PARIS_API) -> str | None:
    """Find which column actually holds this dataset's point geometry.

    One unfiltered record is enough. Returns the column name to use in an
    `in_bbox` filter, or None when no recognisable geometry column exists --
    in which case a bounding-box query cannot work and the caller should say
    so rather than return an empty list.
    """
    sample = fetch_records(dataset, None, base=base, max_records=1,
                           cache_dir=None)
    if not sample:
        return None
    present = set(sample[0])
    for candidate in GEO_FIELD_CANDIDATES:
        if candidate in present:
            return candidate
    # Fall back to anything that smells geographic and parses as a point.
    for key in present:
        if "geo" in key.lower() or "coord" in key.lower():
            if _coerce_point({key: sample[0][key]}) is not None:
                return key
    return None


def fetch_records(
    dataset: str,
    bbox: BoundingBox | None = None,
    base: str = PARIS_API,
    select: str | None = None,
    max_records: int | None = None,
    cache_dir: Path | None = None,
    force: bool = False,
    geo_field: str | None = None,
) -> list[dict]:
    """Page through an Opendatasoft v2.1 dataset and return the records.

    When a bounding box is given, the geometry column is resolved from the
    data rather than assumed, because portals name it differently and a
    filter on the wrong column returns zero rows with a 200 status.

    Results are cached to `cache_dir` keyed on the query, because these
    endpoints are rate-limited and re-running the pipeline should not re-pull
    a hundred thousand rows. Pass `force=True` to refresh.

    Raises:
        RuntimeError: with the responsible host named, if the request cannot
            be made. In a sandboxed environment the usual cause is an egress
            allowlist rather than anything wrong with the query.
    """
    params: dict[str, str | int] = {"limit": PAGE_LIMIT}
    if bbox is not None:
        if geo_field is None:
            geo_field = resolve_geo_field(dataset, base)
            if geo_field is None:
                raise RuntimeError(
                    f"{dataset} has no recognisable point-geometry column, so "
                    f"it cannot be filtered by bounding box. Fetch it "
                    f"unfiltered and filter in Python, or name the column "
                    f"with geo_field=."
                )
            if geo_field != "geo_point_2d":
                log.info("%s: filtering on %r, not geo_point_2d",
                         dataset, geo_field)
        params["where"] = bbox.as_odsql(geo_field)
    if select:
        params["select"] = select

    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = urllib.parse.quote_plus(f"{dataset}|{params.get('where', 'all')}")
        cache_path = cache_dir / f"{key}.json"
        if cache_path.exists() and not force:
            log.info("using cached %s", cache_path.name)
            return json.loads(cache_path.read_text())

    records: list[dict] = []
    offset = 0
    while True:
        params["offset"] = offset
        url = f"{base}/{dataset}/records?" + urllib.parse.urlencode(params)
        payload = _get_json(url)
        page = payload.get("results", [])
        records.extend(page)
        log.info("%s: %d records", dataset, len(records))

        if max_records is not None and len(records) >= max_records:
            records = records[:max_records]
            break
        if len(page) < PAGE_LIMIT:
            break
        offset += PAGE_LIMIT
        if offset >= OFFSET_CEILING:
            log.warning(
                "%s: hit the %d-record offset ceiling. Narrow the bounding "
                "box, or use the /exports/ endpoint for a full extract.",
                dataset, OFFSET_CEILING,
            )
            break
        time.sleep(0.1)

    if cache_path is not None:
        cache_path.write_text(json.dumps(records))
    return records


#: Every outbound host this module touches, with what it is used for. Printed
#: by the CLI before any network mode runs, so that the set of things being
#: contacted is visible without reading the source or a packet capture.
SOURCE_MANIFEST: tuple[dict[str, str], ...] = (
    {
        "host": "opendata.paris.fr",
        "endpoint": f"{PARIS_API}/{LIGHTING_DATASET}/records",
        "dataset": LIGHTING_DATASET,
        "title": "Eclairage public (street lighting)",
        "publisher": "Ville de Paris",
        "licence": "ODbL — share-alike on derived databases",
        "used_for": "exposed elements: one row per lamp, with id and position",
    },
    {
        "host": "opendata.paris.fr",
        "endpoint": f"{PARIS_API}/{SIGNALS_DATASET}/records",
        "dataset": SIGNALS_DATASET,
        "title": "Signalisation lumineuse tricolore (traffic signals)",
        "publisher": "Ville de Paris",
        "licence": "ODbL — share-alike on derived databases",
        "used_for": "exposed elements in a second Urban Sector",
    },
    {
        "host": "opendata.enedis.fr",
        "endpoint": f"{ENEDIS_API}/{SUBSTATION_DATASET}/records",
        "dataset": SUBSTATION_DATASET,
        "title": "Postes électriques HTA/BT (distribution substations)",
        "publisher": "Enedis",
        "licence": "Licence Ouverte 2.0 — indicative, not for DT-DICT",
        "used_for": "roots of the dependency graph; without them it is 2 tiers",
    },
    {
        "host": "data.geopf.fr",
        "endpoint": IGN_ELEVATION_API,
        "dataset": "ign_rge_alti_wld",
        "title": "RGE ALTI / LiDAR HD elevation",
        "publisher": "IGN",
        "licence": "Licence Ouverte 2.0",
        "used_for": "ground height per asset; the whole hazard side rests on it",
    },
)


def describe_sources() -> str:
    """The outbound host list, for printing before a network run."""
    lines = ["Outbound hosts and datasets this run may contact:"]
    for entry in SOURCE_MANIFEST:
        lines.append(f"  {entry['host']}  →  {entry['dataset']}")
        lines.append(f"      {entry['title']}  [{entry['publisher']}]")
        lines.append(f"      licence: {entry['licence']}")
        lines.append(f"      used for: {entry['used_for']}")
    lines.append("  No other host is contacted. Run with -v to log every "
                 "request URL.")
    return "\n".join(lines)


def _get_json(url: str, retries: int = 3) -> dict:
    host = urllib.parse.urlparse(url).netloc
    log.debug("GET %s", url)
    last: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "rbe-cascade/0.1 (research)"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2**attempt)
                last = exc
                continue
            raise RuntimeError(f"{host} returned HTTP {exc.code} for {url}") from exc
        except Exception as exc:  # noqa: BLE001 - re-raised with context below
            last = exc
            if attempt < retries - 1:
                time.sleep(2**attempt)
                continue
    raise RuntimeError(
        f"could not reach {host}. If this is a sandboxed environment, the "
        f"host is probably not on the egress allowlist; add it, or download "
        f"the dataset and use `load_local` instead. Underlying error: {last}"
    )


def load_local(path: Path | str) -> list[dict]:
    """Read a dataset downloaded by hand from an open data portal.

    The fallback when the fetching above cannot reach the host: download the
    CSV, GeoJSON or JSON export from the portal and point this at it. The
    records come back in the same shape `fetch_records` returns, so
    everything downstream is identical.

    Handles the three export formats the Paris portal offers:

    - CSV, semicolon-delimited as Opendatasoft exports it, with the geometry
      in a single `geo_point_2d` column as "lat, lon"
    - GeoJSON, where the properties and the geometry are separate
    - JSON, already a list of records

    Raises:
        ValueError: on an unrecognised extension or an empty file.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")

    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text())
        records = payload if isinstance(payload, list) else payload.get("results", [])
    elif suffix == ".geojson":
        payload = json.loads(path.read_text())
        records = []
        for feature in payload.get("features", []):
            record = dict(feature.get("properties", {}))
            geometry = feature.get("geometry")
            if geometry:
                record["geo_shape"] = {"geometry": geometry}
            records.append(record)
    elif suffix in (".csv", ".tsv", ".txt"):
        import csv

        # Opendatasoft exports semicolon-delimited by default, but a
        # re-saved file is often comma-delimited; sniff rather than assume.
        sample = path.open(encoding="utf-8-sig").read(8192)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=";,\t")
        except csv.Error:
            dialect = csv.excel
            dialect.delimiter = ";"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            records = [
                _parse_csv_geometry(row) for row in csv.DictReader(handle, dialect=dialect)
            ]
    else:
        raise ValueError(
            f"unsupported extension {suffix!r}; expected .csv, .json or .geojson"
        )

    if not records:
        raise ValueError(f"{path} contained no records")
    log.info("loaded %d records from %s", len(records), path.name)
    return records


def _parse_csv_geometry(row: dict) -> dict:
    """Turn a CSV geometry column into the shape `_coerce_point` expects.

    Opendatasoft writes `geo_point_2d` as the string "48.8566, 2.3522" --
    latitude first, which is the opposite of GeoJSON and the single most
    likely thing to be silently reversed.
    """
    value = row.get("geo_point_2d") or row.get("Geo Point")
    if isinstance(value, str) and "," in value:
        try:
            lat_text, lon_text = value.split(",")[:2]
            row = dict(row)
            row["geo_point_2d"] = {
                "lat": float(lat_text.strip()),
                "lon": float(lon_text.strip()),
            }
        except ValueError:
            pass
    return row


def _coerce_point(record: dict) -> tuple[float, float] | None:
    """Pull (lon, lat) out of a record, tolerating the usual field spellings.

    Opendatasoft exposes geometry as `geo_point_2d` in several shapes
    depending on dataset vintage: a dict with lon/lat, a [lat, lon] list, or
    a GeoJSON point. Rather than assume one, try each and say so when none
    matches -- a silent wrong-way-round lat/lon is the single easiest way to
    produce a plausible map of the wrong place.
    """
    for key in ("geo_point_2d", "geopoint", "geo_shape"):
        value = record.get(key)
        if value is None:
            continue
        if isinstance(value, dict):
            if "lon" in value and "lat" in value:
                return float(value["lon"]), float(value["lat"])
            geometry = value.get("geometry", value)
            coords = geometry.get("coordinates") if isinstance(geometry, dict) else None
            if coords and len(coords) >= 2:
                return float(coords[0]), float(coords[1])
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            # Opendatasoft's bare list form is [lat, lon].
            return float(value[1]), float(value[0])
    for lon_key, lat_key in (("longitude", "latitude"), ("lon", "lat"), ("x", "y")):
        if lon_key in record and lat_key in record:
            return float(record[lon_key]), float(record[lat_key])
    return None


def _first(record: dict, *keys: str, default=None):
    """First present, non-null value among `keys`, case-insensitively."""
    lowered = {k.lower(): v for k, v in record.items()}
    for key in keys:
        value = lowered.get(key.lower())
        if value not in (None, ""):
            return value
    return default


def describe_schema(records: list[dict], n: int = 3) -> str:
    """Field names and sample values, for checking against the live dataset.

    Printed by the CLI on a real-data run. The published schema has changed
    before and will again; this makes a mismatch visible immediately rather
    than as a silently empty column three steps later.
    """
    if not records:
        return "no records"
    keys = sorted({k for r in records[:200] for k in r})
    lines = [f"{len(records)} records, {len(keys)} fields:"]
    for key in keys:
        samples = [repr(r.get(key)) for r in records[:n] if r.get(key) not in (None, "")]
        lines.append(f"  {key:<24} {', '.join(samples[:n]) or '(empty in sample)'}")
    return "\n".join(lines)


def lamps_to_assets(
    records: list[dict], bbox: BoundingBox | None = None
) -> list[Asset]:
    """Convert "Eclairage public" rows into model assets.

    One row is one lamp; several lamps share a support, so identifiers are
    made unique by row rather than by COD_OUVRAG. Elevation is left at zero
    and filled later by `attach_elevations`.
    """
    assets: list[Asset] = []
    skipped = 0
    for i, record in enumerate(records):
        point = _coerce_point(record)
        if point is None:
            skipped += 1
            continue
        lon, lat = point
        if bbox is not None and not bbox.contains(lon, lat):
            continue
        ident = _first(record, "foyer", "cod_ouvrag", "objectid", default=f"row{i}")
        assets.append(
            Asset(
                id=f"streetlight-{ident}-{i}",
                kind="streetlight",
                x=lon,
                y=lat,
                elevation=0.0,
                threshold_m=FAILURE_THRESHOLD_M["streetlight"],
                sector=SECTOR_TRANSPORT,
                requires=frozenset({ELECTRIC}),
            )
        )
    if skipped:
        log.warning("%d lighting rows had no usable geometry", skipped)
    return assets


def signals_to_assets(
    records: list[dict], bbox: BoundingBox | None = None
) -> list[Asset]:
    """Convert "Signalisation lumineuse tricolore" rows into model assets."""
    assets: list[Asset] = []
    for i, record in enumerate(records):
        point = _coerce_point(record)
        if point is None:
            continue
        lon, lat = point
        if bbox is not None and not bbox.contains(lon, lat):
            continue
        ident = _first(record, "foyer", "cod_ouvrag", "objectid", default=f"row{i}")
        assets.append(
            Asset(
                id=f"traffic_signal-{ident}-{i}",
                kind="traffic_signal",
                x=lon,
                y=lat,
                elevation=0.0,
                threshold_m=FAILURE_THRESHOLD_M["traffic_signal"],
                sector=SECTOR_TRANSPORT,
                requires=frozenset({ELECTRIC}),
            )
        )
    return assets


def substations_to_assets(
    records: list[dict], bbox: BoundingBox | None = None
) -> list[Asset]:
    """Convert Enedis HTA/BT substation points into model assets.

    Enedis publishes these under Licence Ouverte with the caveat that they
    are indicative and carry no accuracy guarantee, and that they must not be
    used in place of a DT-DICT declaration. For a risk model that is
    acceptable; for anything involving a digger it is not.
    """
    assets: list[Asset] = []
    for i, record in enumerate(records):
        point = _coerce_point(record)
        if point is None:
            continue
        lon, lat = point
        if bbox is not None and not bbox.contains(lon, lat):
            continue
        ident = _first(record, "code", "id", "objectid", default=f"row{i}")
        assets.append(
            Asset(
                id=f"substation-{ident}-{i}",
                kind="substation",
                x=lon,
                y=lat,
                elevation=0.0,
                threshold_m=FAILURE_THRESHOLD_M["substation"],
                sector=SECTOR_ENERGY,
                provides=frozenset({ELECTRIC}),
            )
        )
    return assets


def attach_elevations(
    assets: list[Asset],
    batch: int = 200,
    cache_path: Path | None = None,
    resource: str = "ign_rge_alti_wld",
) -> list[Asset]:
    """Fill in ground elevation from the IGN elevation API.

    The flood model is a fill against the elevation field, so this is the
    input the whole hazard side rests on; with every asset at zero the water
    surface is meaningless. Results are cached because the API is rate-limited
    and elevations do not change.

    Coordinates are sent in WGS84 and heights come back in metres above the
    IGN69 datum.
    """
    cache: dict[str, float] = {}
    if cache_path is not None and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text())

    out: list[Asset] = []
    pending = [a for a in assets if f"{a.x:.6f},{a.y:.6f}" not in cache]
    log.info("elevation: %d cached, %d to fetch", len(assets) - len(pending),
             len(pending))

    for start in range(0, len(pending), batch):
        chunk = pending[start : start + batch]
        params = {
            "lon": "|".join(f"{a.x:.6f}" for a in chunk),
            "lat": "|".join(f"{a.y:.6f}" for a in chunk),
            "resource": resource,
            "delimiter": "|",
            "indent": "false",
            "measures": "false",
            "zonly": "true",
        }
        url = f"{IGN_ELEVATION_API}?" + urllib.parse.urlencode(params)
        payload = _get_json(url)
        heights = payload.get("elevations", [])
        if len(heights) != len(chunk):
            raise RuntimeError(
                f"IGN returned {len(heights)} elevations for {len(chunk)} points"
            )
        for asset, height in zip(chunk, heights):
            value = height if isinstance(height, (int, float)) else height.get("z")
            cache[f"{asset.x:.6f},{asset.y:.6f}"] = float(value)
        if cache_path is not None:
            Path(cache_path).write_text(json.dumps(cache))
        log.info("elevation: %d/%d", min(start + batch, len(pending)), len(pending))
        time.sleep(0.2)

    for asset in assets:
        z = cache.get(f"{asset.x:.6f},{asset.y:.6f}")
        if z is None or z < -100:  # IGN returns -99999 outside coverage
            log.warning("no elevation for %s, dropping", asset.id)
            continue
        # `replace` rather than a field-by-field rebuild: this function only
        # changes elevation, and listing the other fields by hand means every
        # field added to Asset later is silently dropped here.
        out.append(replace(asset, elevation=z))
    return out


def to_local_metres(assets: list[Asset]) -> list[Asset]:
    """Reproject degrees to a local metric frame centred on the data.

    An equirectangular approximation about the study area's mean latitude.
    Over a few kilometres the error against a proper projection is well under
    a metre, which is far below the positional accuracy of the inputs; over a
    region it would not be, and this would need a real projection.
    """
    if not assets:
        return []
    lat0 = float(np.mean([a.y for a in assets]))
    lon0 = float(np.mean([a.x for a in assets]))
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat0))
    return [
        replace(a,
                x=(a.x - lon0) * m_per_deg_lon,
                y=(a.y - lat0) * m_per_deg_lat)
        for a in assets
    ]


def infer_cabinets(
    street_assets: list[Asset],
    lamps_per_cabinet: int = LAMPS_PER_CABINET,
    confidence: float = INFERRED_CONFIDENCE,
    lon_scale: float = 1.0,
    defer_elevation: bool = False,
    method: str = "voronoi",
    seeds=None,
) -> tuple[list[Asset], list[Dependency]]:
    """Infer feeder cabinets and which street furniture each one feeds.

    Two methods, and the default changed to `voronoi` on measured grounds.

    `voronoi` places sources by k-means and assigns every asset to its
    nearest source, after Hahmann and Kedrowski (COSIT 2024), who model
    utility service areas as Voronoi polygons around the supplying asset.
    It also accepts published cabinet positions as `seeds`, which turns the
    inference into a reconstruction -- the capability worth having, and the
    reason `cities.PUBLISHED_CABINET_SOURCES` exists.

    `hilbert` is the original: sort along a space-filling curve, cut into
    fixed-length runs. Kept because the run length encodes the Ville de
    Paris CCTP figure of about 60 lamps per armoire, which is a real
    constraint that the Voronoi partition does not respect -- a source in a
    dense quarter can collect far more than any cabinet would carry.

    Why the default moved: a Hilbert run is contiguous along a
    one-dimensional curve, not in the plane, so wherever the curve folds a
    run straddles the fold. Measured on randomly scattered assets, about
    20% of them end up on a cabinet that is not their nearest, stable across
    every asset count and group size tried, with a median excess of 20-110 m.
    That misassignment scatters each cabinet's dependents away from the
    cabinet's own position, which decorrelates them from its flood exposure
    and understates the cascade by roughly a tenth. Correlated exposure is
    the entire reason a cascade term is worth having, so diluting it is the
    one error this model cannot afford.

    `service_areas.compare_assignments` reproduces that measurement on any
    dataset, and it is a self-check rather than a proof: real cabling
    follows streets and ducts, which neither method sees.

    Args:
        method: "voronoi" (default) or "hilbert".
        seeds: (k, 2) published cabinet positions in the assets' own
            coordinates. Voronoi only; raises confidence from 0.45 to 0.75.

    Returns:
        (cabinet assets, dependencies from cabinet to each member).
    """
    if method not in ("voronoi", "hilbert"):
        raise ValueError(
            f"unknown method {method!r}; use 'voronoi' or 'hilbert'"
        )
    if method == "voronoi":
        from .service_areas import build_service_areas

        cabinets, deps, _ = build_service_areas(
            street_assets, seeds=seeds, lamps_per_cabinet=lamps_per_cabinet,
            lon_scale=lon_scale,
            confidence=None if seeds is not None else confidence,
            defer_elevation=defer_elevation,
        )
        return cabinets, deps
    if seeds is not None:
        raise ValueError("published seeds require method='voronoi'")
    return _infer_cabinets_hilbert(
        street_assets, lamps_per_cabinet, confidence, lon_scale,
        defer_elevation,
    )


def _infer_cabinets_hilbert(
    street_assets: list[Asset],
    lamps_per_cabinet: int = LAMPS_PER_CABINET,
    confidence: float = INFERRED_CONFIDENCE,
    lon_scale: float = 1.0,
    defer_elevation: bool = False,
) -> tuple[list[Asset], list[Dependency]]:
    """Infer feeder cabinets by grouping nearby street furniture.

    This is the substitute for the field the open export omits, and it should
    be read as such. Assets are sorted on a space-filling curve so that
    consecutive entries are spatially close, then cut into runs of
    `lamps_per_cabinet`; each run gets a cabinet at its centroid. The run
    length is the Ville de Paris CCTP figure of about 60 lamps per armoire.

    What this gets right: the scale of the grouping, and therefore roughly
    how much of the network a single cabinet failure takes out. What it gets
    wrong: which specific lamps share a cabinet, almost everywhere. The
    dependencies are therefore emitted at low confidence, and the Monte Carlo
    bands in `propagate_with_confidence_bands` are the honest reading of the
    result.

    Args:
        lon_scale: multiplier applied to x before the space-filling sort,
            for coordinates in degrees. A degree of longitude is shorter than
            a degree of latitude everywhere but the equator (about 0.66 of it
            at the latitude of Paris), so sorting raw degrees stretches each
            group east-west. Pass cos(latitude); pass 1.0 for coordinates
            already in metres.
        defer_elevation: leave cabinet elevation at zero for a later lookup
            instead of deriving it from the members.

            Deriving it is the wrong answer on real data and worth spelling
            out, because it silently disables the whole cascade. A cabinet
            put at the median elevation of the sixty assets it feeds sits
            several metres above the lowest of them, since those sixty span
            whatever terrain the group covers. Flood water deep enough to
            reach the low-lying lamps then never reaches any cabinet, no
            cabinet ever fails, nothing propagates, and every cascade figure
            comes out identical to the published method -- not because
            dependency does not matter but because the geometry was invented.
            A cabinet stands at a specific place; sample the ground there.

    Returns:
        (cabinet assets, dependencies from cabinet to each member).
    """
    if not street_assets:
        return [], []

    order = _hilbert_order(
        np.array([a.x for a in street_assets]) * lon_scale,
        np.array([a.y for a in street_assets]),
    )
    ordered = [street_assets[i] for i in order]

    cabinets: list[Asset] = []
    deps: list[Dependency] = []
    for group_index, start in enumerate(range(0, len(ordered), lamps_per_cabinet)):
        members = ordered[start : start + lamps_per_cabinet]
        cx = float(np.mean([m.x for m in members]))
        cy = float(np.mean([m.y for m in members]))
        # Fallback only, for a network with no elevation service behind it:
        # the median of the members, which is biased high for the reason in
        # the docstring above. The real-data path defers and looks up the
        # ground at the cabinet's own position.
        cz = 0.0 if defer_elevation else float(
            np.median([m.elevation for m in members])
        )
        cabinet = Asset(
            id=f"feeder_cabinet-inferred-{group_index:04d}",
            kind="feeder_cabinet",
            x=cx, y=cy, elevation=cz,
            threshold_m=FAILURE_THRESHOLD_M["feeder_cabinet"],
            sector=SECTOR_ENERGY,
            requires=frozenset({ELECTRIC}),
            provides=frozenset({ELECTRIC}),
        )
        cabinets.append(cabinet)
        for member in members:
            deps.append(
                Dependency(cabinet.id, member.id, strength=1.0,
                           confidence=confidence, service_type=ELECTRIC)
            )
    return cabinets, deps


def _hilbert_order(x: np.ndarray, y: np.ndarray, bits: int = 10) -> np.ndarray:
    """Indices that sort points along a Hilbert curve.

    Grouping lamps into cabinets needs consecutive entries to be spatially
    close. Sorting by x then y fails at every row change, putting the two
    ends of a street in different groups; a Hilbert curve keeps locality in
    both axes, so a run of 60 consecutive entries is a compact patch rather
    than a stripe.

    Coordinates are quantised to a 2^bits grid before ordering, which at the
    default is about 2 m over a 2 km study area -- finer than the grouping
    needs.

    Both axes are divided by the SAME span, so the aspect ratio survives
    quantisation. Normalising each axis to fill the grid independently is the
    obvious implementation and it is wrong here: it stretches the narrow axis
    until the study area is square, which makes groups elongated on the
    ground, and it silently cancels any scale factor applied to one axis
    beforehand.
    """
    n = 1 << bits
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x0, y0 = float(x.min()), float(y.min())
    span = max(float(x.max()) - x0, float(y.max()) - y0)
    if span < 1e-12:
        xi = np.zeros(len(x), dtype=int)
        yi = np.zeros(len(y), dtype=int)
    else:
        factor = (n - 1) / span
        xi = np.clip(((x - x0) * factor).astype(int), 0, n - 1)
        yi = np.clip(((y - y0) * factor).astype(int), 0, n - 1)

    distances = np.empty(len(xi), dtype=np.int64)
    for k in range(len(xi)):
        px, py, d, s = int(xi[k]), int(yi[k]), 0, n // 2
        while s > 0:
            rx = 1 if (px & s) > 0 else 0
            ry = 1 if (py & s) > 0 else 0
            d += s * s * ((3 * rx) ^ ry)
            if ry == 0:  # rotate the quadrant
                if rx == 1:
                    px, py = s - 1 - px, s - 1 - py
                px, py = py, px
            s //= 2
        distances[k] = d
    return np.argsort(distances, kind="stable")


def connect_to_substations(
    cabinets: list[Asset],
    substations: list[Asset],
    confidence: float = SURVEYED_CONFIDENCE,
) -> list[Dependency]:
    """Attach each cabinet to its nearest HTA/BT substation.

    Nearest-substation is a weaker assumption than it looks, because LV
    feeders follow streets rather than straight lines and a cabinet is not
    always on the closest one. It is still better grounded than the lamp
    grouping above, since the substation positions are real, so it carries a
    higher confidence -- but it is inference too.
    """
    if not substations or not cabinets:
        return []
    sx = np.array([s.x for s in substations])
    sy = np.array([s.y for s in substations])
    deps = []
    for cabinet in cabinets:
        d2 = (sx - cabinet.x) ** 2 + (sy - cabinet.y) ** 2
        nearest = substations[int(np.argmin(d2))]
        deps.append(
            Dependency(nearest.id, cabinet.id, strength=0.98,
                       confidence=confidence, service_type=ELECTRIC)
        )
    return deps


def load_cabinet_assignments(
    path: Path, assets: list[Asset], confidence: float = SURVEYED_CONFIDENCE
) -> list[Dependency]:
    """Build dependencies from a real lamp-to-cabinet table, when one exists.

    The hook for the COD_ARMOIRE field if the Ville de Paris releases it, via
    CADA or a convention. Expects a CSV with columns `asset_id` and
    `cabinet_id`. Supplying this replaces `infer_cabinets` entirely and the
    confidence bands collapse, which is the point of asking for it.
    """
    import csv

    known = {a.id for a in assets}
    deps: list[Dependency] = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            asset_id, cabinet_id = row["asset_id"], row["cabinet_id"]
            if asset_id not in known:
                log.warning("assignment references unknown asset %s", asset_id)
                continue
            deps.append(
                Dependency(cabinet_id, asset_id, strength=1.0,
                           confidence=confidence, service_type=ELECTRIC)
            )
    return deps


def build_paris_network(
    bbox: BoundingBox = SEINE_CORRIDOR,
    cache_dir: Path | None = Path("data/cache"),
    max_lamps: int | None = 4000,
    cabinet_assignments: Path | None = None,
) -> AssetNetwork:
    """Assemble the full network for a Paris study area.

    Fetches lighting and signals from the Ville de Paris, substations from
    Enedis, elevations from IGN, then either loads real cabinet assignments
    or infers them.
    """
    cache_dir = Path(cache_dir) if cache_dir else None

    lamps = lamps_to_assets(
        fetch_records(LIGHTING_DATASET, bbox, cache_dir=cache_dir,
                      max_records=max_lamps),
        bbox,
    )
    signals = signals_to_assets(
        fetch_records(SIGNALS_DATASET, bbox, cache_dir=cache_dir,
                      max_records=max_lamps),
        bbox,
    )
    try:
        substations = substations_to_assets(
            fetch_records(SUBSTATION_DATASET, bbox, base=ENEDIS_API,
                          cache_dir=cache_dir),
            bbox,
        )
        if not substations:
            found = search_catalog(ENEDIS_API, "poste")
            log.warning(
                "Enedis returned no substations in %s. Datasets matching "
                "'poste' on that portal: %s. Run with --diagnose for the "
                "field list.",
                bbox,
                ", ".join(
                    f"{d['dataset_id']} ({d['records']} rows)" for d in found
                ) or "none",
            )
    except RuntimeError as exc:
        log.warning("Enedis unavailable (%s); continuing without substations", exc)
        substations = []

    log.info("fetched %d lamps, %d signals, %d substations",
             len(lamps), len(signals), len(substations))

    street = lamps + signals
    if not street:
        raise RuntimeError(
            f"no street assets inside {bbox}. Check the bounding box and the "
            f"field names reported by describe_schema()."
        )

    # Cabinets are placed before elevations are fetched, so that each one's
    # ground height is sampled at its own position in the same pass as the
    # assets it feeds. Deriving it from the members instead puts every
    # cabinet above the lowest lamp it serves and silently kills the cascade.
    if cabinet_assignments is not None:
        cabinets, deps = [], load_cabinet_assignments(cabinet_assignments, street)
    else:
        lat0 = float(np.mean([a.y for a in street]))
        cabinets, deps = infer_cabinets(
            street,
            lon_scale=math.cos(math.radians(lat0)),
            defer_elevation=True,
        )

    located = attach_elevations(
        street + cabinets + substations,
        cache_path=(cache_dir / "elevations.json") if cache_dir else None,
    )
    located = to_local_metres(located)

    surviving = {a.id for a in located}
    deps = [
        d for d in deps
        if d.upstream in surviving and d.downstream in surviving
    ]
    cabinets_local = [a for a in located if a.kind == "feeder_cabinet"]
    substations_local = [a for a in located if a.kind == "substation"]
    deps += connect_to_substations(cabinets_local, substations_local)

    return AssetNetwork(assets=located, dependencies=deps)
