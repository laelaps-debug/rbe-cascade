"""A local web UI for picking a study area and checking it before running.

No web framework. The repository's claim is that it runs from a clean clone,
and adding Flask or FastAPI to the install for an optional interface would
weaken it. Seven JSON routes and a static page need no more than
`http.server`. The serving itself is therefore pure standard library; pandas
is imported for the results table, but it is already a dependency of the
model this interface drives, so it adds nothing to the install.

Two design rules shape what is here.

**The UI emits commands; the CLI executes them.** Every route that does real
work returns, alongside its result, the `rbe-cascade ...` invocation that
reproduces it. Nothing computed here is computed only here -- the routes call
the same functions the CLI calls. A UI with its own copy of the logic is a
second implementation to keep in sync, and it is how the two drift.

**Fetch once, then stay local.** Assets and their elevations are fetched per
study area and held in memory, so the pre-flight verdict recomputes on every
slider move without touching the network. That is what makes a live readout
affordable, and it is the whole point of the interface: the activation
criterion is knowable before the expensive part, and the old workflow made
you spend ten minutes to learn it.

Binds to localhost only. There is no authentication because there is nothing
to authenticate to; do not put it on a routable address.
"""

from __future__ import annotations

import json
import logging
import threading
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import preflight
from .cities import CITIES, Protocol, capability_table, discover_collections, get_city
from .network import Asset

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "webui"


@dataclass
class Session:
    """Everything fetched so far, so the pre-flight stays off the network."""

    assets: list[Asset] = field(default_factory=list)
    city_key: str = "paris"
    bbox: tuple[float, float, float, float] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def key(self, city_key: str, bbox) -> bool:
        return self.city_key == city_key and self.bbox == tuple(bbox)


SESSION = Session()


# --------------------------------------------------------------------------
# Route handlers. Each returns (status, payload).
# --------------------------------------------------------------------------


def route_cities(_: dict) -> tuple[int, Any]:
    """Which cities exist, and what each one can actually support."""
    return 200, {
        "cities": capability_table(),
        "note": (
            "Topology 'inferred' means the cabinet-to-lamp assignment is not "
            "published and is guessed from proximity, so the confidence "
            "bands stay wide. A city that publishes it is worth more than any "
            "modelling work on one that does not."
        ),
    }


def route_discover(body: dict) -> tuple[int, Any]:
    """Ask a city's service what it actually serves.

    The answer to an unverified binding, and the step that was skipped before
    the Enedis substation query came back empty and was read as "no
    substations here".
    """
    city = get_city(body.get("city", "grand-lyon"))
    if city.protocol is not Protocol.OGC_FEATURES:
        from .paris import search_catalog

        found = search_catalog(city.base_url, body.get("keyword", "eclairage"))
        return 200, {"protocol": city.protocol.value, "results": found}
    return 200, {
        "protocol": city.protocol.value,
        "results": discover_collections(city, body.get("keyword", "")),
    }


def route_sources(body: dict) -> tuple[int, Any]:
    """Per-source health: reachable, geometry column resolved, rows in bbox."""
    from .paris import ENEDIS_API, SUBSTATION_DATASET, BoundingBox
    from .paris import fetch_records as paris_fetch
    from .paris import resolve_geo_field

    city = get_city(body.get("city", "paris"))
    bbox = tuple(body.get("bbox") or city.bbox)
    rows = []

    for layer in city.layers:
        entry = {
            "role": layer.role, "dataset": layer.dataset,
            "title": layer.title, "licence": layer.licence,
            "host": city.base_url.split("/")[2],
            "verified_binding": layer.verified,
        }
        try:
            sample = paris_fetch(
                layer.dataset, None, base=city.base_url, max_records=1,
                cache_dir=None,
            ) if city.protocol is Protocol.OPENDATASOFT else []
            entry["reachable"] = True
            if city.protocol is Protocol.OPENDATASOFT:
                entry["geo_field"] = resolve_geo_field(
                    layer.dataset, city.base_url
                )
                inside = paris_fetch(
                    layer.dataset, BoundingBox(*bbox), base=city.base_url,
                    max_records=1, cache_dir=None,
                    geo_field=entry["geo_field"],
                )
                entry["rows_in_bbox"] = len(inside) > 0
                entry["status"] = "ok" if inside else "reachable, none in bbox"
            else:
                entry["status"] = "protocol not probed here; use discover"
            _ = sample
        except Exception as exc:  # noqa: BLE001 — surfaced to the UI
            entry["reachable"] = False
            entry["status"] = str(exc)
        rows.append(entry)

    # Substations are Enedis rather than the city, and they are what give the
    # dependency graph its roots, so they get their own row.
    substation = {
        "role": "substations", "dataset": SUBSTATION_DATASET,
        "title": "Postes électriques HTA/BT", "licence": "Licence Ouverte 2.0",
        "host": "opendata.enedis.fr", "verified_binding": False,
    }
    try:
        geo = resolve_geo_field(SUBSTATION_DATASET, ENEDIS_API)
        substation["geo_field"] = geo
        inside = paris_fetch(
            SUBSTATION_DATASET, BoundingBox(*bbox), base=ENEDIS_API,
            max_records=1, cache_dir=None, geo_field=geo,
        )
        substation["reachable"] = True
        substation["rows_in_bbox"] = len(inside) > 0
        substation["status"] = (
            "ok" if inside else
            "reachable, none in this bbox — the graph will be two tiers deep "
            "and only cabinets can start a cascade"
        )
    except Exception as exc:  # noqa: BLE001
        substation["reachable"] = False
        substation["status"] = str(exc)
    rows.append(substation)

    return 200, {"city": city.key, "bbox": list(bbox), "sources": rows,
                 "command": "rbe-cascade --diagnose -v"}


def route_area_search(body: dict) -> tuple[int, Any]:
    """Tile a bounding box and score each candidate's terrain.

    Step A1: a flat tile is rejected however low-lying it is, because a
    planar fill over flat ground floods everything at once or nothing at all.
    """
    import numpy as np

    from .cities import fetch_layer
    from .paris import BoundingBox, attach_elevations, lamps_to_assets

    city = get_city(body.get("city", "paris"))
    outer = tuple(body.get("bbox") or city.bbox)
    n = max(1, int(body.get("tiles", 4)))
    sample = max(20, int(body.get("sample", 120)))
    cache_dir = Path(body.get("cache_dir", "data/cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    lons = np.linspace(outer[0], outer[2], n + 1)
    lats = np.linspace(outer[1], outer[3], n + 1)
    tiles = []

    for i in range(n):
        for j in range(n):
            box = (float(lons[i]), float(lats[j]),
                   float(lons[i + 1]), float(lats[j + 1]))
            entry = {"id": f"t{i}{j}", "bbox": list(box)}
            try:
                records = fetch_layer(
                    city, "lamps", bbox=box, limit=sample, cache_dir=cache_dir
                )
                assets = lamps_to_assets(records, BoundingBox(*box))
                if len(assets) < 40:
                    entry.update(status="too few assets", n=len(assets),
                                 accept=False)
                else:
                    located = attach_elevations(
                        assets, cache_path=cache_dir / "elevations.json"
                    )
                    summary = preflight.terrain_summary(located)
                    entry.update(summary)
                    entry["accept"] = summary["usable"]
                    entry["status"] = summary["reason"]
            except Exception as exc:  # noqa: BLE001
                entry.update(status=str(exc), accept=False, n=0)
            tiles.append(entry)

    accepted = sorted(
        [t for t in tiles if t.get("accept")], key=lambda t: t.get("p15", 1e9)
    )
    return 200, {
        "tiles": tiles,
        "accepted": [t["id"] for t in accepted],
        "best": accepted[0] if accepted else None,
        "command": (
            f"rbe-cascade --find-area --tiles {n} --bbox "
            + " ".join(f"{v:.4f}" for v in outer)
        ),
    }


def route_fetch(body: dict) -> tuple[int, Any]:
    """Fetch a study area once; every later pre-flight is then local."""
    from .cities import fetch_layer
    from .paris import (
        BoundingBox,
        attach_elevations,
        lamps_to_assets,
        signals_to_assets,
    )

    city = get_city(body.get("city", "paris"))
    bbox = tuple(body.get("bbox") or city.bbox)
    limit = body.get("limit")
    cache_dir = Path(body.get("cache_dir", "data/cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    box = BoundingBox(*bbox)

    # Signals are a Paris convenience, not a requirement: a city that
    # publishes only lamps still gives a network, so a missing role is skipped
    # rather than failing the fetch.
    assets: list[Asset] = []
    missing: list[str] = []
    for role, convert in (("lamps", lamps_to_assets),
                          ("signals", signals_to_assets)):
        if city.layer(role) is None:
            missing.append(role)
            continue
        records = fetch_layer(
            city, role, bbox=bbox, limit=limit, cache_dir=cache_dir
        )
        assets.extend(convert(records, box))

    if not assets:
        return 200, {"n_assets": 0, "roles_missing": missing,
                     "message": "no assets in this box; try another tile"}

    located = attach_elevations(
        assets, cache_path=cache_dir / "elevations.json"
    )
    with SESSION.lock:
        SESSION.assets = located
        SESSION.city_key = city.key
        SESSION.bbox = bbox

    return 200, {
        "n_assets": len(located),
        "n_dropped": len(assets) - len(located),
        "roles_missing": missing,
        "terrain": preflight.terrain_summary(located),
        "attribution": city.attribution,
        "topology": city.topology.value,
        "command": (
            f"rbe-cascade --city {city.key} "
            f"--max-lamps {limit or 100000} --bbox "
            + " ".join(f"{v:.4f}" for v in bbox)
        ),
    }


def route_preflight(body: dict) -> tuple[int, Any]:
    """The live verdict. No network, so it is safe to wire to a slider."""
    import math

    with SESSION.lock:
        assets = list(SESSION.assets)
        bbox = SESSION.bbox
        city_key = SESSION.city_key

    if not assets:
        return 200, {"activates": False, "n_assets": 0,
                     "reason": "no study area loaded yet",
                     "levers": ["Pick a tile and load it."]}

    group_size = int(body.get("group_size", 20))
    lat0 = sum(a.y for a in assets) / len(assets)
    lon_scale = math.cos(math.radians(lat0))

    if "flood_share" in body:
        level = preflight.flood_level_for_share(
            assets, float(body["flood_share"])
        )
    else:
        level = float(body.get("flood_level_m", 0.0))

    verdict = preflight.assess(
        assets, level, group_size=group_size, lon_scale=lon_scale
    )
    payload = verdict.as_dict()
    payload["terrain"] = preflight.terrain_summary(assets)
    payload["command"] = (
        f"rbe-cascade --city {city_key} --max-lamps 100000"
        + (" --bbox " + " ".join(f"{v:.4f}" for v in bbox) if bbox else "")
    )
    return 200, payload


def route_run(body: dict) -> tuple[int, Any]:
    """Run the model on the loaded study area, synthetic city, or Annex D."""
    from .hydrology import RainfallEvent
    from .network import AssetNetwork
    from .paris import infer_cabinets
    from .pipeline import compare
    from .synthetic import build_city

    mode = body.get("mode", "synthetic")
    tuned = bool(body.get("tuned"))

    if mode == "synthetic":
        city = build_city()
        command = "rbe-cascade"
    else:
        with SESSION.lock:
            assets = list(SESSION.assets)
            bbox = SESSION.bbox
            city_key = SESSION.city_key
        if not assets:
            return 400, {"error": "no study area loaded"}
        cabinets, deps = infer_cabinets(
            assets, lamps_per_cabinet=int(body.get("group_size", 20))
        )
        city = AssetNetwork(assets=assets + cabinets, dependencies=deps)
        command = (
            f"rbe-cascade --city {city_key} --max-lamps 100000 --bbox "
            + " ".join(f"{v:.4f}" for v in (bbox or ()))
        )

    event = RainfallEvent(
        name=f"{body.get('rainfall_mm', 62)} mm / {body.get('duration_h', 6)} h",
        depth_mm=float(body.get("rainfall_mm", 62.0)),
        duration_h=float(body.get("duration_h", 6.0)),
        soil_moisture=float(body.get("soil_moisture", 0.82)),
    )
    result = compare(city, event, n_confidence_samples=120)
    diagnostic = result.cascade_diagnostic(city)
    table = pd.DataFrame(result.table())

    return 200, {
        "mode": mode,
        "tuned": tuned,
        "inert": diagnostic is not None,
        "diagnostic": diagnostic,
        "rows": json.loads(table.to_json(orient="records")),
        "assets_in_footprint": int(result.field.wet_mask.sum()),
        "n_assets": city.n,
        "runoff_mm": result.field.runoff_mm,
        "curve_number": result.field.curve_number,
        "command": command,
        "labels": (
            ["TUNED — rainfall raised until the flood reached something"]
            if tuned else []
        ) + (
            ["TOPOLOGY INFERRED — cabinet assignment is not published"]
            if mode != "synthetic" else []
        ),
    }


ROUTES: dict[str, Callable[[dict], tuple[int, Any]]] = {
    "/api/cities": route_cities,
    "/api/discover": route_discover,
    "/api/sources": route_sources,
    "/api/area-search": route_area_search,
    "/api/fetch": route_fetch,
    "/api/preflight": route_preflight,
    "/api/run": route_run,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "rbe-cascade"

    def log_message(self, fmt, *args):  # noqa: A003 — quieter than default
        log.debug("%s - %s", self.address_string(), fmt % args)

    def _send(self, status: int, payload: Any, content_type: str) -> None:
        body = (
            json.dumps(payload, default=str).encode("utf-8")
            if content_type == "application/json" else payload
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 — stdlib naming
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            page = STATIC_DIR / "index.html"
            if not page.exists():
                self._send(500, {"error": f"missing {page}"},
                           "application/json")
                return
            self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/api/cities":
            status, payload = route_cities({})
            self._send(status, payload, "application/json")
            return
        self._send(404, {"error": "not found"}, "application/json")

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        handler = ROUTES.get(path)
        if handler is None:
            self._send(404, {"error": "not found"}, "application/json")
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "body is not JSON"}, "application/json")
            return
        try:
            status, payload = handler(body)
        except Exception as exc:  # noqa: BLE001 — the UI shows the message
            log.exception("route %s failed", path)
            self._send(500, {"error": str(exc)}, "application/json")
            return
        self._send(status, payload, "application/json")


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> int:
    """Run the UI until interrupted."""
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}/"
    print(f"rbe-cascade UI on {url}")
    print("Localhost only, no authentication. Ctrl-C to stop.\n")
    print(f"Cities available: {', '.join(sorted(CITIES))}")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
    return 0
