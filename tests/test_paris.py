"""Tests for the Paris open-data ingestion.

Everything here runs offline. The network calls are not tested — what is
tested is the parsing, reprojection and topology inference around them,
which is where the errors that silently produce a plausible map of the wrong
place actually live.
"""

import json

import numpy as np
import pytest

from rbe_cascade.network import Asset, AssetNetwork, propagate
from rbe_cascade.paris import (
    SEINE_CORRIDOR,
    BoundingBox,
    _coerce_point,
    _first,
    _hilbert_order,
    connect_to_substations,
    describe_schema,
    infer_cabinets,
    lamps_to_assets,
    to_local_metres,
)
from rbe_cascade.synthetic import SECTOR_ENERGY, SECTOR_TRANSPORT


class TestBoundingBox:
    def test_odsql_puts_latitude_first(self):
        # Opendatasoft's in_bbox takes lat, lon, lat, lon. Getting this
        # round the wrong way returns an empty result set rather than an
        # error, which is the worst kind of bug.
        clause = BoundingBox(2.34, 48.83, 2.40, 48.86).as_odsql()
        assert clause == "in_bbox(geo_point_2d, 48.83, 2.34, 48.86, 2.4)"

    def test_contains(self):
        assert SEINE_CORRIDOR.contains(2.37, 48.845)
        assert not SEINE_CORRIDOR.contains(2.30, 48.845)
        assert not SEINE_CORRIDOR.contains(2.37, 48.90)


class TestCoercePoint:
    def test_dict_with_lon_lat(self):
        assert _coerce_point({"geo_point_2d": {"lon": 2.35, "lat": 48.85}}) == (
            2.35, 48.85
        )

    def test_bare_list_is_lat_lon(self):
        # Opendatasoft's list form is [lat, lon], the opposite of GeoJSON.
        assert _coerce_point({"geo_point_2d": [48.85, 2.35]}) == (2.35, 48.85)

    def test_geojson_geometry_is_lon_lat(self):
        record = {"geo_shape": {"geometry": {"type": "Point",
                                             "coordinates": [2.35, 48.85]}}}
        assert _coerce_point(record) == (2.35, 48.85)

    def test_separate_columns(self):
        assert _coerce_point({"longitude": 2.35, "latitude": 48.85}) == (2.35, 48.85)

    def test_missing_geometry_returns_none(self):
        assert _coerce_point({"foyer": "X1"}) is None

    def test_all_forms_agree(self):
        forms = [
            {"geo_point_2d": {"lon": 2.35, "lat": 48.85}},
            {"geo_point_2d": [48.85, 2.35]},
            {"geo_shape": {"geometry": {"coordinates": [2.35, 48.85]}}},
            {"longitude": 2.35, "latitude": 48.85},
        ]
        assert len({_coerce_point(f) for f in forms}) == 1


class TestFieldLookup:
    def test_case_insensitive(self):
        assert _first({"COD_OUVRAG": "A1"}, "cod_ouvrag") == "A1"

    def test_falls_through_to_the_next_key(self):
        assert _first({"objectid": 7}, "foyer", "cod_ouvrag", "objectid") == 7

    def test_empty_string_is_not_a_value(self):
        assert _first({"foyer": "", "cod_ouvrag": "B2"}, "foyer", "cod_ouvrag") == "B2"

    def test_default(self):
        assert _first({}, "nope", default="fallback") == "fallback"


class TestLampsToAssets:
    def test_builds_assets_with_unique_ids(self):
        records = [
            {"foyer": "F1", "geo_point_2d": {"lon": 2.36, "lat": 48.84}},
            {"foyer": "F1", "geo_point_2d": {"lon": 2.37, "lat": 48.845}},
        ]
        assets = lamps_to_assets(records)
        assert len(assets) == 2
        assert len({a.id for a in assets}) == 2  # shared FOYER must not collide
        assert all(a.sector == SECTOR_TRANSPORT for a in assets)

    def test_rows_without_geometry_are_skipped(self):
        records = [{"foyer": "F1"},
                   {"foyer": "F2", "geo_point_2d": {"lon": 2.36, "lat": 48.84}}]
        assert len(lamps_to_assets(records)) == 1

    def test_bbox_filters(self):
        records = [
            {"foyer": "in", "geo_point_2d": {"lon": 2.37, "lat": 48.845}},
            {"foyer": "out", "geo_point_2d": {"lon": 2.20, "lat": 48.90}},
        ]
        assets = lamps_to_assets(records, SEINE_CORRIDOR)
        assert len(assets) == 1
        assert "in" in assets[0].id


class TestReprojection:
    def test_degrees_become_plausible_metres(self):
        a = Asset("a", "streetlight", 2.3500, 48.8500, 35.0, 0.5, SECTOR_TRANSPORT)
        b = Asset("b", "streetlight", 2.3600, 48.8500, 35.0, 0.5, SECTOR_TRANSPORT)
        out = to_local_metres([a, b])
        separation = abs(out[1].x - out[0].x)
        # 0.01 degrees of longitude at 48.85 N is about 733 m.
        assert 700 < separation < 760

    def test_latitude_separation(self):
        a = Asset("a", "streetlight", 2.35, 48.8500, 35.0, 0.5, SECTOR_TRANSPORT)
        b = Asset("b", "streetlight", 2.35, 48.8600, 35.0, 0.5, SECTOR_TRANSPORT)
        out = to_local_metres([a, b])
        assert 1090 < abs(out[1].y - out[0].y) < 1130

    def test_elevation_and_metadata_survive(self):
        a = Asset("a", "streetlight", 2.35, 48.85, 33.7, 0.55, SECTOR_TRANSPORT)
        out = to_local_metres([a])[0]
        assert out.elevation == 33.7
        assert out.threshold_m == 0.55
        assert out.sector == SECTOR_TRANSPORT
        assert out.id == "a"

    def test_empty_input(self):
        assert to_local_metres([]) == []


class TestHilbertOrder:
    def test_is_a_permutation(self):
        rng = np.random.default_rng(0)
        x, y = rng.uniform(0, 1000, 500), rng.uniform(0, 1000, 500)
        order = _hilbert_order(x, y)
        assert sorted(order.tolist()) == list(range(500))

    def test_preserves_locality_better_than_row_major(self):
        """Why a space-filling curve rather than sorting by x then y.

        On a grid, lexicographic order jumps the full width at every row
        change. Hilbert order does not, so consecutive runs stay compact --
        which is what makes a run of 60 a plausible cabinet group.
        """
        g = np.arange(16)
        xx, yy = np.meshgrid(g, g)
        x, y = xx.ravel().astype(float), yy.ravel().astype(float)

        def mean_step(order):
            px, py = x[order], y[order]
            return float(np.mean(np.hypot(np.diff(px), np.diff(py))))

        hilbert = _hilbert_order(x, y)
        lexicographic = np.lexsort((y, x))
        assert mean_step(hilbert) < mean_step(lexicographic)

    def test_handles_degenerate_extent(self):
        # All points identical: no range to scale against, must not divide
        # by zero.
        order = _hilbert_order(np.zeros(10), np.zeros(10))
        assert len(order) == 10


class TestCabinetInference:
    @pytest.fixture
    def street(self):
        rng = np.random.default_rng(3)
        return [
            Asset(f"s{i}", "streetlight", float(rng.uniform(0, 1000)),
                  float(rng.uniform(0, 1000)), float(rng.uniform(30, 40)),
                  0.55, SECTOR_TRANSPORT)
            for i in range(250)
        ]

    def test_group_size_follows_the_cctp_prior(self, street):
        """The prior is "about 60 lamps per armoire", not an exact divisor.

        Hilbert cuts the ordering into runs and ceils the remainder;
        Voronoi rounds, because k is a count of sources to place rather than
        a number of runs. Both honour the prior, so the test is on the
        average group size rather than on either one's arithmetic.
        """
        for method in ("voronoi", "hilbert"):
            cabinets, deps = infer_cabinets(
                street, lamps_per_cabinet=60, method=method
            )
            assert len(deps) == 250, method
            assert 45 <= 250 / len(cabinets) <= 75, method

    def test_hilbert_ceils_the_remainder(self, street):
        cabinets, _ = infer_cabinets(
            street, lamps_per_cabinet=60, method="hilbert"
        )
        assert len(cabinets) == 5  # 250 / 60, rounded up

    def test_an_unknown_method_is_rejected(self, street):
        with pytest.raises(ValueError, match="unknown method"):
            infer_cabinets(street, method="kmeans")

    def test_every_asset_gets_exactly_one_cabinet(self, street):
        _, deps = infer_cabinets(street)
        downstream = [d.downstream for d in deps]
        assert sorted(downstream) == sorted(a.id for a in street)

    def test_inferred_dependencies_carry_low_confidence(self, street):
        _, deps = infer_cabinets(street)
        assert all(d.confidence < 0.6 for d in deps)

    def test_cabinets_are_energy_sector(self, street):
        cabinets, _ = infer_cabinets(street)
        assert all(c.sector == SECTOR_ENERGY for c in cabinets)

    def test_cabinet_sits_among_the_assets_it_feeds(self, street):
        cabinets, deps = infer_cabinets(street, lamps_per_cabinet=60)
        by_id = {a.id: a for a in street}
        for cabinet in cabinets:
            members = [by_id[d.downstream] for d in deps if d.upstream == cabinet.id]
            xs = [m.x for m in members]
            ys = [m.y for m in members]
            assert min(xs) <= cabinet.x <= max(xs)
            assert min(ys) <= cabinet.y <= max(ys)

    def test_cabinet_elevation_is_the_median_not_the_mean(self, street):
        # One asset in a hole must not drag the cabinet down with it.
        members = [
            Asset(f"m{i}", "streetlight", float(i), 0.0, 40.0, 0.55, SECTOR_TRANSPORT)
            for i in range(9)
        ] + [Asset("deep", "streetlight", 9.0, 0.0, -50.0, 0.55, SECTOR_TRANSPORT)]
        cabinets, _ = infer_cabinets(members, lamps_per_cabinet=10)
        assert cabinets[0].elevation == pytest.approx(40.0)

    def test_empty_input(self):
        assert infer_cabinets([]) == ([], [])

    def test_result_forms_a_valid_network_that_propagates(self, street):
        cabinets, deps = infer_cabinets(street)
        net = AssetNetwork(assets=street + cabinets, dependencies=deps)
        assert not net.has_cycle()
        d = np.zeros(net.n)
        d[net.index(cabinets[0].id)] = 1.0
        out = propagate(net, d)
        assert out.converged
        # The cabinet's own group loses service at the inferred confidence.
        fed = [dep.downstream for dep in deps if dep.upstream == cabinets[0].id]
        assert out.service_loss[net.index(fed[0])] == pytest.approx(
            deps[0].confidence
        )


class TestSubstationConnection:
    def test_each_cabinet_joins_its_nearest_substation(self):
        subs = [
            Asset("sub-near", "substation", 0.0, 0.0, 35.0, 0.45, SECTOR_ENERGY),
            Asset("sub-far", "substation", 5000.0, 0.0, 35.0, 0.45, SECTOR_ENERGY),
        ]
        cab = Asset("cab", "feeder_cabinet", 100.0, 0.0, 35.0, 0.25, SECTOR_ENERGY)
        deps = connect_to_substations([cab], subs)
        assert len(deps) == 1
        assert deps[0].upstream == "sub-near"

    def test_higher_confidence_than_the_lamp_grouping(self):
        subs = [Asset("s", "substation", 0.0, 0.0, 35.0, 0.45, SECTOR_ENERGY)]
        cab = Asset("c", "feeder_cabinet", 10.0, 0.0, 35.0, 0.25, SECTOR_ENERGY)
        sub_dep = connect_to_substations([cab], subs)[0]
        _, lamp_deps = infer_cabinets(
            [Asset("l", "streetlight", 0.0, 0.0, 35.0, 0.55, SECTOR_TRANSPORT)]
        )
        assert sub_dep.confidence > lamp_deps[0].confidence

    def test_no_substations_gives_no_dependencies(self):
        cab = Asset("c", "feeder_cabinet", 0.0, 0.0, 35.0, 0.25, SECTOR_ENERGY)
        assert connect_to_substations([cab], []) == []


class TestSchemaReport:
    def test_lists_fields_and_samples(self):
        out = describe_schema([{"foyer": "F1", "pw_lampe": 70},
                               {"foyer": "F2", "pw_lampe": 100}])
        assert "foyer" in out and "pw_lampe" in out
        assert "2 records" in out

    def test_empty(self):
        assert describe_schema([]) == "no records"


class TestLoadLocal:
    """The fallback route: a file downloaded by hand from the portal."""

    def test_opendatasoft_csv(self, tmp_path):
        from rbe_cascade.paris import load_local

        p = tmp_path / "eclairage.csv"
        p.write_text(
            "foyer;pw_lampe;geo_point_2d\n"
            "F1;70;48.8450, 2.3700\n"
            "F2;100;48.8460, 2.3710\n",
            encoding="utf-8",
        )
        records = load_local(p)
        assert len(records) == 2
        # "48.845, 2.37" is lat first; reversing it would place the asset in
        # the Gulf of Guinea and nothing downstream would complain.
        assert _coerce_point(records[0]) == (2.37, 48.845)

    def test_comma_delimited_csv_also_works(self, tmp_path):
        from rbe_cascade.paris import load_local

        p = tmp_path / "x.csv"
        p.write_text("foyer,geo_point_2d\nF1,\"48.8450, 2.3700\"\n", encoding="utf-8")
        assert _coerce_point(load_local(p)[0]) == (2.37, 48.845)

    def test_geojson(self, tmp_path):
        from rbe_cascade.paris import load_local

        p = tmp_path / "x.geojson"
        p.write_text(json.dumps({
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"foyer": "F1"},
                "geometry": {"type": "Point", "coordinates": [2.37, 48.845]},
            }],
        }))
        records = load_local(p)
        assert records[0]["foyer"] == "F1"
        assert _coerce_point(records[0]) == (2.37, 48.845)

    def test_json_list(self, tmp_path):
        from rbe_cascade.paris import load_local

        p = tmp_path / "x.json"
        p.write_text(json.dumps([{"foyer": "F1",
                                  "geo_point_2d": {"lon": 2.37, "lat": 48.845}}]))
        assert len(load_local(p)) == 1

    def test_csv_and_geojson_give_the_same_point(self, tmp_path):
        from rbe_cascade.paris import load_local

        csv_path = tmp_path / "a.csv"
        csv_path.write_text("foyer;geo_point_2d\nF1;48.8450, 2.3700\n",
                            encoding="utf-8")
        geo_path = tmp_path / "a.geojson"
        geo_path.write_text(json.dumps({
            "features": [{"properties": {"foyer": "F1"},
                          "geometry": {"type": "Point",
                                       "coordinates": [2.37, 48.845]}}]
        }))
        assert _coerce_point(load_local(csv_path)[0]) == (
            _coerce_point(load_local(geo_path)[0])
        )

    def test_missing_file(self, tmp_path):
        from rbe_cascade.paris import load_local

        with pytest.raises(FileNotFoundError):
            load_local(tmp_path / "nope.csv")

    def test_unsupported_extension(self, tmp_path):
        from rbe_cascade.paris import load_local

        p = tmp_path / "x.shp"
        p.write_bytes(b"\x00")
        with pytest.raises(ValueError, match="unsupported extension"):
            load_local(p)

    def test_empty_file_rejected(self, tmp_path):
        from rbe_cascade.paris import load_local

        p = tmp_path / "x.json"
        p.write_text("[]")
        with pytest.raises(ValueError, match="no records"):
            load_local(p)


class TestGeoFieldResolution:
    """Why the geometry column is resolved rather than assumed.

    An in_bbox filter on a column that does not exist returns an empty
    result set with a 200 status — indistinguishable from an area with no
    assets in it. That is exactly what the first Enedis call did.
    """

    def test_bbox_clause_takes_the_resolved_field_name(self):
        from rbe_cascade.paris import BoundingBox

        bbox = BoundingBox(2.34, 48.83, 2.40, 48.86)
        assert bbox.as_odsql("geo_point") == (
            "in_bbox(geo_point, 48.83, 2.34, 48.86, 2.4)"
        )

    def test_candidates_include_the_common_spellings(self):
        from rbe_cascade.paris import GEO_FIELD_CANDIDATES

        for name in ("geo_point_2d", "geo_point", "geo_shape"):
            assert name in GEO_FIELD_CANDIDATES

    def test_resolution_prefers_the_conventional_name(self, monkeypatch):
        import rbe_cascade.paris as paris

        monkeypatch.setattr(
            paris, "fetch_records",
            lambda *a, **k: [{"geo_shape": {}, "geo_point_2d": {}, "foyer": "F1"}],
        )
        assert paris.resolve_geo_field("x") == "geo_point_2d"

    def test_resolution_falls_through_to_an_alternative(self, monkeypatch):
        import rbe_cascade.paris as paris

        monkeypatch.setattr(
            paris, "fetch_records",
            lambda *a, **k: [{"geo_point": {"lon": 2.3, "lat": 48.8}}],
        )
        assert paris.resolve_geo_field("x") == "geo_point"

    def test_resolution_returns_none_without_geometry(self, monkeypatch):
        import rbe_cascade.paris as paris

        monkeypatch.setattr(paris, "fetch_records",
                            lambda *a, **k: [{"code": "A1", "nom": "x"}])
        assert paris.resolve_geo_field("x") is None

    def test_bbox_fetch_refuses_a_dataset_with_no_geometry(self, monkeypatch):
        import rbe_cascade.paris as paris
        from rbe_cascade.paris import SEINE_CORRIDOR

        monkeypatch.setattr(paris, "resolve_geo_field", lambda *a, **k: None)
        with pytest.raises(RuntimeError, match="no recognisable point-geometry"):
            paris.fetch_records("x", SEINE_CORRIDOR, cache_dir=None)
