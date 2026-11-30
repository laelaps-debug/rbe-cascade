"""Tests for road connectivity and Annex D B2.4.

B2.4.v2 is the indicator that matters most here, so most of these tests are
networks small enough to reason about by hand: a square where the detour is
known exactly, a chain with no redundancy at all, a bridge whose removal
disconnects the graph.
"""

import pytest

from rbe_cascade.annex_d import (
    B2_4_SPEC,
    CONTEXTUALISED_BENCHMARKS,
    DEVIATIONS,
    Component,
    Performance,
    assess_b2_4,
)
from rbe_cascade.roads import (
    RoadNetwork,
    RoadSegment,
    alternative_route_analysis,
    b2_1_v4_redundancy_share,
    b2_4_e1_network_density,
    b2_4_e2_low_lying_share,
    b2_4_v2_no_alternative_share,
    synthetic_grid,
)

HIGH = 100.0   # well above any flood level used below
LOW = 10.0     # well below


def seg(sid, u, v, length=100.0, elevation=HIGH, critical=False):
    return RoadSegment(sid, u, v, length, elevation, critical)


class TestRoadSegment:
    def test_zero_length_rejected(self):
        with pytest.raises(ValueError, match="positive length"):
            RoadSegment("x", "a", "b", 0.0, 30.0)

    def test_loop_rejected(self):
        with pytest.raises(ValueError, match="loop"):
            RoadSegment("x", "a", "a", 100.0, 30.0)


class TestRoadNetwork:
    def test_duplicate_ids_rejected(self):
        with pytest.raises(ValueError, match="unique"):
            RoadNetwork([seg("a", "1", "2"), seg("a", "2", "3")])

    def test_total_length(self):
        net = RoadNetwork([seg("a", "1", "2", 150.0), seg("b", "2", "3", 250.0)])
        assert net.total_length_m == pytest.approx(400.0)

    def test_flooded_is_inclusive_of_the_benchmark(self):
        # Annex D B2.4-e2 counts a segment at or below the benchmark, so a
        # segment exactly at the level must be included.
        net = RoadNetwork([seg("a", "1", "2", elevation=30.0)])
        assert net.flooded(30.0) == {"a"}
        assert net.flooded(29.99) == set()


class TestShortestPath:
    @pytest.fixture
    def square(self):
        # 1 -- 2
        # |    |     every side 100 m
        # 4 -- 3
        return RoadNetwork([
            seg("n", "1", "2"), seg("e", "2", "3"),
            seg("s", "3", "4"), seg("w", "4", "1"),
        ])

    def test_direct_edge(self, square):
        assert square.shortest_path_length_m("1", "2") == pytest.approx(100.0)

    def test_detour_when_the_direct_edge_is_excluded(self, square):
        # Round the other three sides: 300 m.
        assert square.shortest_path_length_m("1", "2", excluded={"n"}) == (
            pytest.approx(300.0)
        )

    def test_none_when_disconnected(self, square):
        assert square.shortest_path_length_m(
            "1", "2", excluded={"n", "w"}
        ) is None

    def test_self_distance_is_zero(self, square):
        assert square.shortest_path_length_m("1", "1") == 0.0

    def test_unknown_junction(self, square):
        assert square.shortest_path_length_m("1", "99") is None

    def test_picks_the_cheaper_of_two_routes(self):
        net = RoadNetwork([
            seg("long", "a", "b", 900.0), seg("m1", "a", "m", 100.0),
            seg("m2", "m", "b", 100.0),
        ])
        assert net.shortest_path_length_m("a", "b") == pytest.approx(200.0)


class TestAlternativeRoutes:
    def test_a_square_has_an_alternative_when_nothing_floods(self):
        net = RoadNetwork([
            seg("n", "1", "2", critical=True), seg("e", "2", "3"),
            seg("s", "3", "4"), seg("w", "4", "1"),
        ])
        verdicts = alternative_route_analysis(net, flood_level_m=0.0)
        assert len(verdicts) == 1
        assert verdicts[0].has_alternative
        # Detour is the other three sides; baseline is the direct edge.
        assert verdicts[0].detour_m == pytest.approx(300.0)
        assert verdicts[0].baseline_m == pytest.approx(100.0)

    def test_no_alternative_when_the_ring_is_broken_elsewhere(self):
        # The critical segment itself is dry; a flooded segment on the far
        # side of the ring severs the only alternative. Annex D's wording is
        # about the route, so this must count as having no alternative.
        net = RoadNetwork([
            seg("n", "1", "2", critical=True),
            seg("e", "2", "3"),
            seg("s", "3", "4", elevation=LOW),
            seg("w", "4", "1"),
        ])
        verdicts = alternative_route_analysis(net, flood_level_m=20.0)
        assert not verdicts[0].has_alternative
        assert "no surviving route" in verdicts[0].reason

    def test_detour_beyond_tolerance_counts_as_no_alternative(self):
        # 100 m direct, 9 km detour. At 25 km/h that is about 21 minutes
        # extra, over a 15-minute tolerance.
        net = RoadNetwork([
            seg("direct", "a", "b", 100.0, critical=True),
            seg("far1", "a", "x", 4500.0), seg("far2", "x", "b", 4500.0),
        ])
        verdicts = alternative_route_analysis(net, flood_level_m=0.0)
        assert not verdicts[0].has_alternative
        assert verdicts[0].extra_minutes > 15.0

    def test_a_generous_tolerance_accepts_the_same_detour(self):
        net = RoadNetwork([
            seg("direct", "a", "b", 100.0, critical=True),
            seg("far1", "a", "x", 4500.0), seg("far2", "x", "b", 4500.0),
        ])
        verdicts = alternative_route_analysis(net, 0.0, max_extra_minutes=60.0)
        assert verdicts[0].has_alternative

    def test_detour_is_measured_against_the_dry_shortest_path(self):
        """A segment that was never the fastest route is not penalised twice.

        Here the critical segment is 800 m but a 200 m route already exists,
        so losing the critical segment costs nothing at all.
        """
        net = RoadNetwork([
            seg("slow", "a", "b", 800.0, critical=True),
            seg("f1", "a", "m", 100.0), seg("f2", "m", "b", 100.0),
        ])
        verdict = alternative_route_analysis(net, 0.0)[0]
        assert verdict.baseline_m == pytest.approx(200.0)
        assert verdict.extra_minutes == pytest.approx(0.0)
        assert verdict.has_alternative

    def test_speed_must_be_positive(self):
        net = RoadNetwork([seg("a", "1", "2", critical=True)])
        with pytest.raises(ValueError, match="speed"):
            alternative_route_analysis(net, 0.0, speed_kmh=0.0)


class TestB24V2:
    def test_a_chain_has_no_redundancy_anywhere(self):
        net = RoadNetwork([
            seg("a", "1", "2", critical=True),
            seg("b", "2", "3", critical=True),
        ])
        assert b2_4_v2_no_alternative_share(net, 0.0) == pytest.approx(100.0)

    def test_a_ring_has_redundancy_everywhere(self):
        net = RoadNetwork([
            seg("n", "1", "2", critical=True), seg("e", "2", "3", critical=True),
            seg("s", "3", "4", critical=True), seg("w", "4", "1", critical=True),
        ])
        assert b2_4_v2_no_alternative_share(net, 0.0) == pytest.approx(0.0)

    def test_length_weighted_not_count_weighted(self):
        # Two critical segments, one 300 m with no alternative and one 100 m
        # with one. By length that is 75%, by count it would be 50%.
        net = RoadNetwork([
            seg("lonely", "1", "2", 300.0, critical=True),
            seg("ring1", "3", "4", 100.0, critical=True),
            seg("ring2", "4", "5", 100.0), seg("ring3", "5", "3", 100.0),
        ])
        assert b2_4_v2_no_alternative_share(net, 0.0) == pytest.approx(75.0)

    def test_empty_critical_set_returns_zero(self):
        net = RoadNetwork([seg("a", "1", "2")])
        assert b2_4_v2_no_alternative_share(net, 0.0) == 0.0

    def test_rises_as_the_flood_removes_redundancy(self):
        grid = synthetic_grid()
        shares = [
            b2_4_v2_no_alternative_share(grid, level)
            for level in (0.0, 31.0, 34.0, 40.0, 60.0)
        ]
        assert shares[0] == pytest.approx(0.0)
        assert all(b >= a - 1e-9 for a, b in zip(shares, shares[1:]))
        assert shares[-1] > shares[0]

    def test_b2_1_v4_is_the_complement(self):
        grid = synthetic_grid()
        for level in (0.0, 33.0, 45.0):
            assert (
                b2_4_v2_no_alternative_share(grid, level)
                + b2_1_v4_redundancy_share(grid, level)
            ) == pytest.approx(100.0)


class TestExposureIndicators:
    def test_density_is_metres_per_square_kilometre(self):
        net = RoadNetwork([seg("a", "1", "2", 5_000.0)])
        assert b2_4_e1_network_density(net, 2.0) == pytest.approx(2_500.0)

    def test_density_rejects_zero_area(self):
        net = RoadNetwork([seg("a", "1", "2")])
        with pytest.raises(ValueError, match="urban area"):
            b2_4_e1_network_density(net, 0.0)

    def test_low_lying_share_is_length_weighted(self):
        net = RoadNetwork([
            seg("low", "1", "2", 300.0, elevation=LOW),
            seg("high", "2", "3", 100.0, elevation=HIGH),
        ])
        assert b2_4_e2_low_lying_share(net, 20.0) == pytest.approx(75.0)

    def test_nothing_below_the_benchmark(self):
        net = RoadNetwork([seg("a", "1", "2", elevation=HIGH)])
        assert b2_4_e2_low_lying_share(net, 20.0) == 0.0


class TestSpecificationFidelity:
    def test_four_indicators_as_table_d2_lists_them(self):
        assert [s.code for s in B2_4_SPEC] == [
            "B2.4.v1", "B2.4.v2", "B2.4-e1", "B2.4-e2"
        ]

    def test_dot_v_is_vulnerability_and_dash_e_is_exposure(self):
        for spec in B2_4_SPEC:
            expected = (
                Component.VULNERABILITY if ".v" in spec.code
                else Component.EXPOSURE
            )
            assert spec.component is expected, spec.code

    def test_every_b2_4_indicator_is_lower_is_better(self):
        # Table D.2 marks all four LIB. B2.1.v4, the public-transit
        # redundancy indicator, is HIB — which is why the two are separate
        # functions rather than one with a sign flip.
        assert all(s.performance is Performance.LIB for s in B2_4_SPEC)

    def test_the_duplicate_code_is_recorded_not_hidden(self):
        assert any("B2.4-e1" in d and "two different" in d for d in DEVIATIONS)
        assert any("Benchmarks column is empty" in d for d in DEVIATIONS)

    def test_benchmarks_exist_for_every_computable_indicator(self):
        computable = {"B2.4.v2", "B2.4-e1", "B2.4-e2"}
        assert computable <= set(CONTEXTUALISED_BENCHMARKS)


class TestAssessment:
    @pytest.fixture
    def grid(self):
        return synthetic_grid()

    def test_vulnerability_coverage_reports_the_missing_indicator(self, grid):
        a = assess_b2_4(grid, flood_level_m=34.0, urban_area_km2=4.0)
        assert a.vulnerability.specified == 2
        assert a.vulnerability.computed == 1
        assert a.vulnerability.coverage == pytest.approx(0.5)
        assert a.vulnerability.unavailable_codes() == ["B2.4.v1"]

    def test_exposure_is_fully_covered(self, grid):
        a = assess_b2_4(grid, flood_level_m=34.0, urban_area_km2=4.0)
        assert a.exposure.coverage == pytest.approx(1.0)

    def test_all_values_are_normalised(self, grid):
        a = assess_b2_4(grid, flood_level_m=34.0, urban_area_km2=4.0)
        for component in (a.exposure, a.vulnerability):
            assert 0.0 <= component.value <= 1.0
            for r in component.results:
                if r.available:
                    assert 0.0 <= r.normalised <= 1.0

    def test_produces_a_risk_category_that_method_py_accepts(self, grid):
        from rbe_cascade.method import risk_value

        a = assess_b2_4(grid, flood_level_m=34.0, urban_area_km2=4.0)
        rc = a.risk_category()
        assert rc.name == "B2.4"
        assert rc.exposed_element == "road transport network"
        rv = risk_value(0.6, rc.exposure_value(), rc.vulnerability_value())
        assert 0.0 <= rv <= 1.0

    def test_weights_inside_each_component_sum_to_one(self, grid):
        a = assess_b2_4(grid, flood_level_m=34.0, urban_area_km2=4.0)
        rc = a.risk_category()
        for indicators in (rc.exposure_indicators, rc.vulnerability_indicators):
            assert sum(i.weight for i in indicators) == pytest.approx(1.0)

    def test_risk_rises_with_the_flood_level(self, grid):
        from rbe_cascade.method import risk_value

        values = []
        for level in (0.0, 32.0, 36.0, 48.0):
            rc = assess_b2_4(grid, level, urban_area_km2=4.0).risk_category()
            values.append(
                risk_value(0.6, rc.exposure_value(), rc.vulnerability_value())
            )
        assert all(b >= a - 1e-9 for a, b in zip(values, values[1:]))
        assert values[-1] > values[0]

    def test_an_uncritical_network_loses_both_vulnerability_indicators(self):
        # With nothing marked critical, B2.4.v2 has no denominator and B2.4.v1
        # has no data, so no Vulnerability Value can be formed at all. That
        # must raise rather than silently return a value built from nothing.
        plain = RoadNetwork([seg("a", "1", "2", elevation=30.0)])
        with pytest.raises(ValueError, match="no vulnerability indicator"):
            assess_b2_4(plain, 35.0, urban_area_km2=1.0)

    def test_report_names_the_unavailable_indicator(self, grid):
        text = assess_b2_4(grid, 34.0, urban_area_km2=4.0).report()
        assert "B2.4.v1" in text
        assert "UNAVAILABLE" in text
        assert "Annex D" in text
        assert "coverage 1/2" in text


class TestB91V5TravelTimes:
    """Annex D B9.1.v5, travel times for aid.

    The Annex's assessment methodology is one line and does not say whether
    the network is the dry one or the flooded one. These tests pin both
    readings, because they give different answers and only one of them is
    about floods.
    """

    @pytest.fixture
    def corridor(self):
        # hq -- a -- b -- c, with one bypass from hq to b.
        return RoadNetwork([
            seg("hq-a", "hq", "a", 1000.0),
            seg("a-b", "a", "b", 1000.0, elevation=LOW),
            seg("b-c", "b", "c", 1000.0),
            seg("bypass", "hq", "b", 5000.0),
        ])

    def test_dry_network_takes_the_direct_route(self, corridor):
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        avg, per = b9_1_v5_travel_time_minutes(corridor, ["b"], "hq", None)
        # 2000 m at 25 km/h = 4.8 minutes.
        assert avg == pytest.approx(4.8)
        assert per == [("b", pytest.approx(4.8))]

    def test_flooding_forces_the_longer_bypass(self, corridor):
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        avg, _ = b9_1_v5_travel_time_minutes(corridor, ["b"], "hq", 20.0)
        # 5000 m bypass at 25 km/h = 12 minutes.
        assert avg == pytest.approx(12.0)

    def test_flooded_reading_is_worse_than_dry(self, corridor):
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        dry, _ = b9_1_v5_travel_time_minutes(corridor, ["b", "c"], "hq", None)
        wet, _ = b9_1_v5_travel_time_minutes(corridor, ["b", "c"], "hq", 20.0)
        assert wet > dry

    def test_an_unreachable_origin_makes_the_average_undefined(self):
        """The case the indicator exists to catch.

        A district cut off from the headquarters does not have a long travel
        time. Substituting a large number would let it average away against
        reachable districts and hide the only result that matters.
        """
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        net = RoadNetwork([
            seg("near", "hq", "a", 1000.0),
            seg("bridge", "a", "island", 1000.0, elevation=LOW),
        ])
        avg, per = b9_1_v5_travel_time_minutes(net, ["a", "island"], "hq", 20.0)
        assert avg is None
        assert dict(per)["island"] is None
        assert dict(per)["a"] is not None

    def test_speed_must_be_positive(self, corridor):
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        with pytest.raises(ValueError, match="speed"):
            b9_1_v5_travel_time_minutes(corridor, ["b"], "hq", None, speed_kmh=0)

    def test_no_origins_rejected(self, corridor):
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        with pytest.raises(ValueError, match="inhabited centre"):
            b9_1_v5_travel_time_minutes(corridor, [], "hq", None)

    def test_one_graph_implementation_serves_three_annex_d_indicators(self):
        """B2.4.v2, B2.1.v4 and B9.1.v5 all reduce to the same search.

        Three indicators, in three different Key Risk Categories, each
        specified by Annex D without a computational procedure, all answered
        by removing flooded segments and running a shortest-path search.
        """
        from rbe_cascade.roads import b9_1_v5_travel_time_minutes

        grid = synthetic_grid()
        assert b2_4_v2_no_alternative_share(grid, 34.0) > 0
        assert b2_1_v4_redundancy_share(grid, 34.0) < 100
        avg, per = b9_1_v5_travel_time_minutes(
            grid, ["n0-11", "n11-11"], "n0-0", None
        )
        assert avg is not None and avg > 0
