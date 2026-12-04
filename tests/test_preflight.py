"""Tests for the pre-flight verdict and the city adapter layer.

The verdict is the whole point of the interface: it answers before the
expensive run whether the cascade can activate. If it is wrong in the
optimistic direction someone wastes ten minutes; if it is wrong in the
pessimistic direction they abandon a study area that would have worked.
"""

import numpy as np
import pytest
from conftest import valley

from rbe_cascade import preflight
from rbe_cascade.cities import (
    CITIES,
    PARIS,
    Protocol,
    Topology,
    capability_table,
    get_city,
)


class TestFloodLevelForShare:
    def test_share_zero_is_the_minimum(self):
        assets = valley(400)
        z = [a.elevation for a in assets]
        assert preflight.flood_level_for_share(assets, 0.0) == pytest.approx(min(z))

    def test_share_one_is_the_maximum(self):
        assets = valley(400)
        z = [a.elevation for a in assets]
        assert preflight.flood_level_for_share(assets, 1.0) == pytest.approx(max(z))

    def test_the_share_is_actually_achieved(self):
        assets = valley(1000)
        z = np.array([a.elevation for a in assets])
        for share in (0.05, 0.15, 0.4):
            level = preflight.flood_level_for_share(assets, share)
            assert float((z <= level).mean()) == pytest.approx(share, abs=0.01)

    def test_out_of_range_rejected(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            preflight.flood_level_for_share(valley(10), 1.5)

    def test_no_assets_rejected(self):
        with pytest.raises(ValueError, match="no assets"):
            preflight.flood_level_for_share([], 0.5)


class TestVerdict:
    def test_activates_when_a_cabinet_is_under_water(self):
        assets = valley(1600)
        level = preflight.flood_level_for_share(assets, 0.15)
        v = preflight.assess(assets, level, group_size=20)
        assert v.activates
        assert v.margin_points > 0
        assert v.headroom_m > 0
        assert "propagates" in v.reason

    def test_inert_when_every_cabinet_is_above_it(self):
        assets = valley(400)
        level = preflight.flood_level_for_share(assets, 0.032)
        v = preflight.assess(assets, level, group_size=60)
        assert not v.activates
        assert v.margin_points < 0
        assert "not a finding about dependency" in v.reason

    def test_the_paris_configuration_is_inert(self):
        """Regression guard on the real failure: 400 assets, 60 per group,
        flood covering 3.2%."""
        assets = valley(400)
        level = preflight.flood_level_for_share(assets, 0.032)
        assert not preflight.assess(assets, level, group_size=60).activates

    def test_the_planned_configuration_activates(self):
        assets = valley(1600)
        level = preflight.flood_level_for_share(assets, 0.15)
        assert preflight.assess(assets, level, group_size=20).activates

    def test_smaller_groups_never_make_things_worse(self):
        assets = valley(1200)
        level = preflight.flood_level_for_share(assets, 0.15)
        lowest = [
            preflight.assess(assets, level, group_size=g,
                             search_levers=False).lowest_cabinet_percentile
            for g in (60, 40, 20, 10)
        ]
        assert all(b <= a + 1e-9 for a, b in zip(lowest, lowest[1:]))

    def test_cabinet_count_follows_the_group_size(self):
        assets = valley(1200)
        level = preflight.flood_level_for_share(assets, 0.15)
        assert preflight.assess(assets, level, group_size=20,
                                search_levers=False).n_cabinets == 60
        assert preflight.assess(assets, level, group_size=60,
                                search_levers=False).n_cabinets == 20

    def test_empty_input_is_handled_not_crashed(self):
        v = preflight.assess([], 30.0)
        assert not v.activates
        assert v.n_assets == 0
        assert v.levers

    def test_margin_is_the_percentile_gap(self):
        assets = valley(1600)
        level = preflight.flood_level_for_share(assets, 0.20)
        v = preflight.assess(assets, level, group_size=20)
        assert v.margin_points == pytest.approx(
            v.flood_share * 100.0 - v.lowest_cabinet_percentile
        )

    def test_as_dict_is_json_serialisable(self):
        import json

        assets = valley(400)
        v = preflight.assess(assets, preflight.flood_level_for_share(assets, 0.1))
        json.dumps(v.as_dict())  # must not raise


class TestLevers:
    def test_suggests_a_group_size_that_actually_works(self):
        """A lever must be checked, not guessed.

        Whatever group size the lever names, applying it has to flip the
        verdict — otherwise the interface is sending someone down a dead end.
        """
        assets = valley(800)
        level = preflight.flood_level_for_share(assets, 0.03)
        v = preflight.assess(assets, level, group_size=60)
        assert not v.activates, "pick an inert configuration or this tests nothing"
        named = [l for l in v.levers if l.startswith("Group at ")]
        assert named, "an inert configuration with a workable lever must name it"
        size = int(named[0].split()[2])
        assert preflight.assess(assets, level, group_size=size,
                                search_levers=False).activates

    def test_warns_when_there_are_too_few_assets(self):
        assets = valley(60)
        level = preflight.flood_level_for_share(assets, 0.05)
        v = preflight.assess(assets, level, group_size=60)
        if not v.activates:
            assert any("asset count drives cabinet count" in l for l in v.levers)

    def test_says_so_when_no_group_size_can_reach_the_water(self):
        assets = valley(800)
        # A flood so shallow that even the finest grouping cannot reach it.
        level = preflight.flood_level_for_share(assets, 0.001)
        v = preflight.assess(assets, level, group_size=60)
        assert not v.activates
        assert any("No group size reaches the water" in l for l in v.levers)

    def test_always_offers_accepting_the_negative_result(self):
        assets = valley(400)
        level = preflight.flood_level_for_share(assets, 0.01)
        v = preflight.assess(assets, level, group_size=60)
        assert any("finding about this area" in l for l in v.levers)


class TestTerrainSummary:
    def test_a_valley_is_usable(self):
        s = preflight.terrain_summary(valley(800, relief=12.0))
        assert s["usable"]
        assert s["iqr_spread"] >= 3.0

    def test_flat_ground_is_rejected_however_low(self):
        # Relief near zero: a planar fill cannot grade a flood here.
        s = preflight.terrain_summary(valley(800, relief=0.2))
        assert not s["usable"]
        assert "too flat" in s["reason"]

    def test_no_assets(self):
        assert preflight.terrain_summary([])["usable"] is False

    def test_percentiles_are_ordered(self):
        s = preflight.terrain_summary(valley(600))
        assert s["min"] <= s["p15"] <= s["median"] <= s["p75"] <= s["max"]


class TestCities:
    def test_paris_is_verified_and_lyon_is_not(self):
        assert PARIS.verified
        assert not get_city("grand-lyon").verified

    def test_paris_topology_is_inferred(self):
        assert PARIS.topology is Topology.INFERRED

    def test_the_default_selection_is_a_verified_city(self):
        """Why the capability table sorts verified-first.

        Grand Lyon has the better topology story and endpoints that have
        never returned a row. Defaulting to it would hand someone a broken
        city because its description reads well.
        """
        assert capability_table()[0]["verified"] is True

    def test_better_topology_wins_among_verified_cities(self):
        rows = capability_table()
        verified = [r for r in rows if r["verified"]]
        rank = {"published": 0, "field_on_lamps": 1, "inferred": 2}
        order = [rank[r["topology"]] for r in verified]
        assert order == sorted(order)

    def test_unknown_city_rejected(self):
        with pytest.raises(ValueError, match="unknown city"):
            get_city("atlantis")

    def test_every_city_declares_a_protocol_and_licences(self):
        for city in CITIES.values():
            assert isinstance(city.protocol, Protocol)
            assert city.layers
            for layer in city.layers:
                assert layer.licence

    def test_paris_layers_carry_their_geo_field(self):
        # Paris is verified precisely because these are known, not assumed.
        for role in ("lamps", "signals"):
            assert PARIS.layer(role).geo_field == "geo_point_2d"

    def test_layer_lookup_returns_none_for_a_missing_role(self):
        assert PARIS.layer("substations") is None

    def test_discovery_is_refused_for_a_non_ogc_city(self):
        from rbe_cascade.cities import discover_collections

        with pytest.raises(ValueError, match="opendatasoft"):
            discover_collections(PARIS)


class TestOgcParsing:
    def test_features_become_records_with_readable_geometry(self):
        """The OGC client's output must be readable by the Paris parser.

        Normalising both protocols to one record shape is what keeps the
        model from needing to know which platform a city publishes on.
        """
        import rbe_cascade.cities as cities
        from rbe_cascade.paris import _coerce_point

        payload = {
            "features": [
                {"properties": {"code_armoi": "A12"},
                 "geometry": {"type": "Point", "coordinates": [4.85, 45.75]}},
            ],
            "links": [],
        }
        original = cities._get_json
        cities._get_json = lambda url: payload
        try:
            records = cities._fetch_ogc_features(
                get_city("grand-lyon"),
                get_city("grand-lyon").layer("lamps"),
                (4.75, 45.70, 4.95, 45.80), None,
            )
        finally:
            cities._get_json = original

        assert len(records) == 1
        assert records[0]["code_armoi"] == "A12"
        assert _coerce_point(records[0]) == (4.85, 45.75)

    def test_pagination_follows_the_next_link(self):
        import rbe_cascade.cities as cities

        pages = {
            "first": {"features": [{"properties": {"i": 1}, "geometry": None}],
                      "links": [{"rel": "next", "href": "second"}]},
            "second": {"features": [{"properties": {"i": 2}, "geometry": None}],
                       "links": []},
        }
        calls = []

        def fake(url):
            calls.append(url)
            return pages["second"] if url == "second" else pages["first"]

        original = cities._get_json
        cities._get_json = fake
        try:
            records = cities._fetch_ogc_features(
                get_city("grand-lyon"),
                get_city("grand-lyon").layer("lamps"),
                (4.75, 45.70, 4.95, 45.80), None,
            )
        finally:
            cities._get_json = original

        assert [r["i"] for r in records] == [1, 2]
        assert calls[-1] == "second"

    def test_limit_stops_pagination(self):
        import rbe_cascade.cities as cities

        page = {
            "features": [{"properties": {"i": k}, "geometry": None}
                         for k in range(5)],
            "links": [{"rel": "next", "href": "more"}],
        }
        original = cities._get_json
        cities._get_json = lambda url: page
        try:
            records = cities._fetch_ogc_features(
                get_city("grand-lyon"),
                get_city("grand-lyon").layer("lamps"),
                (4.75, 45.70, 4.95, 45.80), 3,
            )
        finally:
            cities._get_json = original
        assert len(records) == 3
