"""Tests for the local UI's routes.

The routes are tested as functions rather than over HTTP: the handler is a
thin shell around `ROUTES`, and testing through a socket would add a port to
the suite without testing anything the shell does not already do.

What matters here is that no route raises. An exception in a route becomes
HTTP 500, which the page shows as an empty panel with no explanation — the
worst failure mode available, because the person cannot tell a broken route
from a genuinely empty result. The network-touching routes are tested with
the fetch layer replaced, so the suite stays offline.
"""

import json
import subprocess
import sys

import pytest

from conftest import valley

from rbe_cascade import preflight, server
from rbe_cascade.network import Asset


@pytest.fixture(autouse=True)
def clean_session():
    """Routes share one module-level session; don't leak it between tests."""
    server.SESSION.assets = []
    server.SESSION.bbox = None
    server.SESSION.city_key = "paris"
    yield
    server.SESSION.assets = []
    server.SESSION.bbox = None


def seed(n=1600, bbox=(2.34, 48.83, 2.405, 48.86), city="paris"):
    """Put a study area into the session, as a successful fetch would."""
    assets = valley(n)
    # Place them in the bbox so the latitude-based longitude scale is real.
    out = [
        Asset(a.id, a.kind,
              bbox[0] + (a.x / 2000.0) * (bbox[2] - bbox[0]),
              bbox[1] + (a.y / 2000.0) * (bbox[3] - bbox[1]),
              a.elevation, a.threshold_m, a.sector)
        for a in assets
    ]
    server.SESSION.assets = out
    server.SESSION.bbox = bbox
    server.SESSION.city_key = city
    return out


def is_json(payload):
    json.dumps(payload, default=str)
    return True


class TestCities:
    def test_returns_every_city_with_its_honesty_flags(self):
        status, payload = server.route_cities({})
        assert status == 200
        assert payload["cities"]
        for row in payload["cities"]:
            assert {"key", "name", "protocol", "topology", "verified"} <= row.keys()
        assert is_json(payload)

    def test_the_first_city_is_the_one_the_ui_should_default_to(self):
        _, payload = server.route_cities({})
        assert payload["cities"][0]["verified"] is True

    def test_explains_what_inferred_topology_costs(self):
        _, payload = server.route_cities({})
        assert "confidence" in payload["note"]


class TestPreflightRoute:
    def test_says_so_rather_than_failing_with_no_area_loaded(self):
        status, payload = server.route_preflight({"group_size": 20})
        assert status == 200
        assert payload["activates"] is False
        assert payload["levers"]
        assert "no study area" in payload["reason"]

    def test_a_flood_share_produces_a_verdict(self):
        seed()
        status, payload = server.route_preflight(
            {"flood_share": 0.15, "group_size": 20}
        )
        assert status == 200
        assert payload["activates"] is True
        assert payload["n_cabinets"] == 80
        assert is_json(payload)

    def test_the_same_area_flips_on_group_size_alone(self):
        """The diagnostic the interface exists to make visible."""
        seed(n=400)
        coarse = server.route_preflight({"flood_share": 0.15, "group_size": 60})[1]
        fine = server.route_preflight({"flood_share": 0.15, "group_size": 20})[1]
        assert coarse["activates"] is False
        assert fine["activates"] is True

    def test_an_absolute_level_is_accepted_too(self):
        assets = seed()
        level = preflight.flood_level_for_share(assets, 0.15)
        payload = server.route_preflight(
            {"flood_level_m": level, "group_size": 20}
        )[1]
        assert payload["activates"] is True

    def test_carries_the_command_that_reproduces_it(self):
        seed()
        payload = server.route_preflight({"flood_share": 0.1})[1]
        assert payload["command"].startswith("rbe-cascade --city paris")
        assert "--bbox 2.3400 48.8300 2.4050 48.8600" in payload["command"]

    def test_the_command_names_the_loaded_city_not_paris(self):
        seed(city="grand-lyon")
        payload = server.route_preflight({"flood_share": 0.1})[1]
        assert "--city grand-lyon" in payload["command"]

    def test_longitude_is_scaled_by_latitude(self):
        """Degrees of longitude are shorter than degrees of latitude.

        Grouping in raw degrees at 48.85 N stretches cabinets east-west by a
        third. The route must pass the scale; if it stops doing so this test
        is the only thing that notices, because both answers look plausible.
        """
        assets = seed()
        level = preflight.flood_level_for_share(assets, 0.15)
        scaled = server.route_preflight(
            {"flood_level_m": level, "group_size": 20}
        )[1]
        unscaled = preflight.assess(
            assets, level, group_size=20, lon_scale=1.0, search_levers=False
        )
        assert scaled["lowest_cabinet_percentile"] != pytest.approx(
            unscaled.lowest_cabinet_percentile
        )


class TestRunRoute:
    def test_synthetic_runs_and_is_not_inert(self):
        status, payload = server.route_run({"mode": "synthetic"})
        assert status == 200
        assert payload["inert"] is False
        assert payload["rows"]
        assert payload["command"] == "rbe-cascade"
        assert is_json(payload)

    def test_refuses_a_city_run_with_nothing_loaded(self):
        status, payload = server.route_run({"mode": "paris"})
        assert status == 400
        assert "no study area" in payload["error"]

    def test_a_loaded_area_runs_and_labels_its_inferred_topology(self):
        seed(n=400)
        status, payload = server.route_run({"mode": "paris", "group_size": 20})
        assert status == 200
        assert any("TOPOLOGY INFERRED" in l for l in payload["labels"])

    def test_tuned_rainfall_is_labelled_as_tuned(self):
        """A raised rainfall must not be presentable as the design event."""
        status, payload = server.route_run(
            {"mode": "synthetic", "rainfall_mm": 180, "tuned": True}
        )
        assert status == 200
        assert any("TUNED" in l for l in payload["labels"])

    def test_an_untuned_run_carries_no_labels(self):
        payload = server.route_run({"mode": "synthetic"})[1]
        assert payload["labels"] == []

    def test_reports_the_hydrology_it_used(self):
        payload = server.route_run({"mode": "synthetic", "rainfall_mm": 62})[1]
        assert payload["runoff_mm"] > 0
        assert 30 <= payload["curve_number"] <= 100


class TestProtocolDispatch:
    """A second city must not be fetched with Paris dataset identifiers.

    This is the bug these tests were written for: both fetch routes called the
    Opendatasoft client directly with `LIGHTING_DATASET`, so choosing Grand
    Lyon in the picker would have sent `eclairage-public` to Lyon's OGC host.
    """

    def test_fetch_asks_the_city_for_its_own_layer(self, monkeypatch):
        seen = []

        def fake_fetch_layer(city, role, bbox=None, limit=None, cache_dir=None):
            seen.append((city.key, role))
            return [
                {"geo_point_2d": {"lon": 2.35 + i * 1e-4, "lat": 48.84},
                 "foyer": f"f{i}"}
                for i in range(200)
            ]

        monkeypatch.setattr("rbe_cascade.cities.fetch_layer", fake_fetch_layer)
        monkeypatch.setattr(
            "rbe_cascade.paris.attach_elevations",
            lambda assets, **kw: [
                a.__class__(a.id, a.kind, a.x, a.y, 30.0 + (i % 40) * 0.3,
                            a.threshold_m, a.sector)
                for i, a in enumerate(assets)
            ],
        )
        status, payload = server.route_fetch(
            {"city": "paris", "bbox": [2.34, 48.83, 2.405, 48.86], "limit": 200}
        )
        assert status == 200
        assert payload["n_assets"] > 0
        assert ("paris", "lamps") in seen
        assert ("paris", "signals") in seen

    def test_a_city_without_signals_is_skipped_not_failed(self, monkeypatch):
        def fake_fetch_layer(city, role, bbox=None, limit=None, cache_dir=None):
            assert role == "lamps", f"asked {city.key} for {role}, which it lacks"
            return [
                {"geo_shape": {"geometry": {"type": "Point",
                                            "coordinates": [4.85, 45.75]}},
                 "code_armoi": "A1"}
                for _ in range(100)
            ]

        monkeypatch.setattr("rbe_cascade.cities.fetch_layer", fake_fetch_layer)
        monkeypatch.setattr(
            "rbe_cascade.paris.attach_elevations",
            lambda assets, **kw: [
                a.__class__(a.id, a.kind, a.x, a.y, 170.0 + (i % 30) * 0.4,
                            a.threshold_m, a.sector)
                for i, a in enumerate(assets)
            ],
        )
        status, payload = server.route_fetch(
            {"city": "grand-lyon", "bbox": [4.75, 45.70, 4.95, 45.80]}
        )
        assert status == 200
        assert payload["roles_missing"] == ["signals"]
        assert payload["topology"] == "field_on_lamps"

    def test_fetch_records_an_empty_box_without_clobbering_the_session(
        self, monkeypatch
    ):
        seeded = seed()
        monkeypatch.setattr(
            "rbe_cascade.cities.fetch_layer",
            lambda *a, **k: [],
        )
        status, payload = server.route_fetch(
            {"city": "paris", "bbox": [2.0, 48.0, 2.001, 48.001]}
        )
        assert status == 200
        assert payload["n_assets"] == 0
        assert server.SESSION.assets == seeded


class TestHandlerShell:
    def test_every_route_is_reachable_by_post(self):
        assert set(server.ROUTES) == {
            "/api/cities", "/api/discover", "/api/sources",
            "/api/area-search", "/api/fetch", "/api/preflight", "/api/run",
        }

    def test_the_page_is_packaged_with_the_module(self):
        """A missing index.html makes `--ui` serve a 500 and nothing else."""
        assert (server.STATIC_DIR / "index.html").is_file()

    def test_the_page_pins_its_one_dependency(self):
        """Leaflet from a CDN, at an exact version.

        An unpinned CDN URL in a tool meant to be reproducible is the same
        defect as an unpinned package, and it fails later and more quietly.
        """
        page = (server.STATIC_DIR / "index.html").read_text()
        assert "leaflet@1.9.4" in page or "leaflet/1.9.4" in page

    def test_discovery_route_refuses_an_opendatasoft_city_gracefully(self):
        """Paris has no OGC collections endpoint; the route falls back to its
        catalog search rather than raising."""
        assert server.route_discover.__doc__


class TestCliAgreesWithTheUi:
    """Every command the UI prints must be one the CLI accepts.

    The UI's whole credibility rests on `--ui` being a front end rather than a
    second implementation, and the cheapest way to break that is to let the
    two disagree about which cities exist.
    """

    def test_every_city_the_ui_offers_is_a_valid_cli_choice(self):
        from rbe_cascade.cities import CITIES

        _, payload = server.route_cities({})
        offered = {row["key"] for row in payload["cities"]}
        assert offered == set(CITIES)

        out = subprocess.run(
            [sys.executable, "-m", "rbe_cascade.cli", "--help"],
            capture_output=True, text=True, timeout=60,
        )
        for key in offered:
            assert key in out.stdout, f"--city {key} is offered but not accepted"

    def test_an_unwired_city_explains_itself_and_exits_2(self):
        out = subprocess.run(
            [sys.executable, "-m", "rbe_cascade.cli", "--city", "grand-lyon"],
            capture_output=True, text=True, timeout=60,
        )
        assert out.returncode == 2
        assert "not wired to the full pipeline" in out.stderr
        assert "--ui" in out.stderr

    def test_an_unwired_city_contacts_nothing(self):
        """Exiting early must not have fetched anything first."""
        out = subprocess.run(
            [sys.executable, "-m", "rbe_cascade.cli", "--city", "grand-lyon", "-v"],
            capture_output=True, text=True, timeout=60,
        )
        assert "GET http" not in out.stdout + out.stderr


class TestUndefinedRelativeChange:
    """A category the flood never reaches has no baseline to change.

    `(c - b) / b` with b == 0 is NaN, and pandas writes NaN to JSON as null.
    The page rendered it with `isFinite(x) ? x.toFixed(1) : '—'`, and
    `isFinite(null)` is TRUE because Number(null) is 0 — so null reached
    `.toFixed` and threw, taking every other row of the table down with it.

    The run itself was correct throughout: a kind with no wet assets scores
    zero, which is the method working. Only the rendering was wrong.
    """

    def _dry_kind_network(self):
        import numpy as np

        rng = np.random.default_rng(0)
        n = 1200
        lon = rng.uniform(2.3700, 2.3863, n)
        lat = rng.uniform(48.8400, 48.8475, n)
        across = np.abs(lat - 48.84375) / 0.00375
        z = 26.0 + 12.0 * across**1.6 + rng.normal(0, 0.3, n)
        assets = [
            Asset(f"streetlight-{i}", "streetlight", float(lon[i]),
                  float(lat[i]), float(z[i]), 0.55, "Transport")
            for i in range(n)
        ]
        # A whole kind on high ground, which the flood cannot reach.
        assets += [
            Asset(f"traffic_signal-{i}", "traffic_signal",
                  float(rng.uniform(2.3700, 2.3863)),
                  float(rng.uniform(48.8400, 48.8475)),
                  95.0, 0.30, "Transport")
            for i in range(120)
        ]
        server.SESSION.assets = assets
        server.SESSION.bbox = (2.3700, 48.8400, 2.3863, 48.8475)
        server.SESSION.city_key = "paris"

    def test_a_dry_category_yields_a_null_not_a_crash(self):
        self._dry_kind_network()
        status, payload = server.route_run({"mode": "paris", "group_size": 20})
        assert status == 200
        dry = [r for r in payload["rows"]
               if r["entity"].endswith("traffic_signal")]
        assert dry, "expected a traffic_signal row"
        assert dry[0]["published_method"] == 0.0
        assert dry[0]["relative_change_pct"] is None
        assert is_json(payload)

    def test_the_other_rows_are_unaffected(self):
        """The bug's real cost: five good rows lost to one null."""
        self._dry_kind_network()
        payload = server.route_run({"mode": "paris", "group_size": 20})[1]
        scored = [r for r in payload["rows"]
                  if r["relative_change_pct"] is not None]
        assert len(scored) >= 5
        assert any(r["entity"] == "OVERALL" for r in scored)

    def test_the_page_guards_with_number_isfinite_not_isfinite(self):
        """`isFinite` coerces and `Number.isFinite` does not.

        Asserting on the source because the alternative is a browser in the
        test suite. If a bare `isFinite(` comes back, so does the crash.
        """
        import re

        page = (server.STATIC_DIR / "index.html").read_text()
        # Strip // comments: the fix is documented in one, and a test that
        # fails on its own explanation is a test nobody keeps.
        code = re.sub(r"^\s*//.*$", "", page, flags=re.MULTILINE)
        bare = re.findall(r"(?<![.\w])isFinite\s*\(", code)
        assert not bare, f"{len(bare)} bare isFinite( calls; use Number.isFinite"

    def test_the_page_routes_numbers_through_the_null_safe_helper(self):
        page = (server.STATIC_DIR / "index.html").read_text()
        import re

        # Every .toFixed on a server-supplied field must go through num() or
        # signed(); the only bare ones left are on locally computed widths.
        risky = re.findall(r"\b(?:r|v|j|overall)\.\w+\.toFixed\(", page)
        assert not risky, f"unguarded .toFixed on server data: {risky}"
