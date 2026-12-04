"""Service-type filtering and Voronoi service areas.

Both changes answer Hahmann and Kedrowski, "An Ontology and Geospatial
Knowledge Graph for Reasoning About Cascading Failures" (COSIT 2024,
doi:10.4230/LIPIcs.COSIT.2024.21).

The filter is the one that matters. Reachability is not dependence: an asset
serving a whole area serves everything in it, but a water outage does not
darken a substation. Propagating over raw reachability overstates the
cascade, and the overstatement compounds per hop. On today's single-utility
graph the filter is a no-op -- which is exactly why it has to be tested on a
graph that is not single-utility, or it tests nothing at all.
"""

import numpy as np
import pytest
from conftest import valley

from rbe_cascade import service_areas as sa
from rbe_cascade.hydrology import RainfallEvent
from rbe_cascade.network import (
    COMMUNICATION,
    ELECTRIC,
    WATER,
    Asset,
    AssetNetwork,
    Dependency,
    propagate,
)
from rbe_cascade.paris import infer_cabinets
from rbe_cascade.pipeline import compare
from rbe_cascade.synthetic import SECTOR_TRANSPORT, build_city


def mixed_utility_graph():
    """A substation, a water pump and a street light.

    The pump needs power; the light needs power and nothing else. An edge
    from the pump to the light is the error under test -- reachable, but not
    a dependency, because street lights do not drink.
    """
    assets = [
        Asset("sub", "substation", 0, 0, 10.0, 0.45, "Energy",
              provides=frozenset({ELECTRIC})),
        Asset("pump", "pump", 10, 0, 8.0, 0.30, "Water",
              requires=frozenset({ELECTRIC}), provides=frozenset({WATER})),
        Asset("light", "streetlight", 20, 0, 9.0, 0.55, SECTOR_TRANSPORT,
              requires=frozenset({ELECTRIC})),
    ]
    deps = [
        Dependency("sub", "pump", 1.0, 1.0, service_type=ELECTRIC),
        Dependency("sub", "light", 1.0, 1.0, service_type=ELECTRIC),
        Dependency("pump", "light", 1.0, 1.0, service_type=WATER),  # the error
    ]
    return AssetNetwork(assets=assets, dependencies=deps)


class TestServiceTypeFilter:
    def test_a_light_does_not_depend_on_water(self):
        net = mixed_utility_graph()
        filtered, dropped = net.filter_by_service_type()
        assert len(dropped) == 1
        assert (dropped[0].upstream, dropped[0].downstream) == ("pump", "light")
        assert len(filtered.dependencies) == 2

    def test_the_power_edges_survive(self):
        _, dropped = mixed_utility_graph().filter_by_service_type()
        kept = mixed_utility_graph().filter_by_service_type()[0].dependencies
        assert all(d.service_type == ELECTRIC for d in kept)

    def test_filtering_lowers_the_cascade(self):
        """The overstatement the filter removes, measured.

        If this ever comes out equal, the filter has stopped doing anything
        and the mixed graph above has lost its cross-type edge.
        """
        net = mixed_utility_graph()
        direct = np.array([0.8, 0.0, 0.0])
        unfiltered = propagate(net, direct).service_loss
        filtered = propagate(net.filter_by_service_type()[0], direct).service_loss
        assert filtered[2] < unfiltered[2]

    def test_it_is_a_no_op_on_the_synthetic_city(self):
        """Today's graph is type-correct, so no published number moves."""
        city = build_city()
        filtered, dropped = city.filter_by_service_type()
        assert dropped == []
        assert len(filtered.dependencies) == len(city.dependencies)

    def test_an_unannotated_graph_passes_untouched(self):
        """Absent information is not evidence of independence.

        A graph with no service types must behave exactly as before rather
        than silently emptying itself.
        """
        assets = [
            Asset("a", "substation", 0, 0, 10.0, 0.45, "Energy"),
            Asset("b", "streetlight", 1, 0, 10.0, 0.55, SECTOR_TRANSPORT),
        ]
        net = AssetNetwork(assets, [Dependency("a", "b")])
        filtered, dropped = net.filter_by_service_type()
        assert dropped == []
        assert len(filtered.dependencies) == 1

    def test_a_typed_edge_into_an_unstated_asset_is_kept(self):
        assets = [
            Asset("a", "substation", 0, 0, 10.0, 0.45, "Energy"),
            Asset("b", "streetlight", 1, 0, 10.0, 0.55, SECTOR_TRANSPORT),
        ]
        net = AssetNetwork(assets, [Dependency("a", "b", service_type=WATER)])
        assert net.filter_by_service_type()[1] == []

    def test_coverage_distinguishes_clean_from_unchecked(self):
        """Without this, a no-op filter and a correct graph look identical."""
        assert build_city().service_type_coverage()["edges_typed"] == 1.0

        bare = AssetNetwork(
            [Asset("a", "substation", 0, 0, 10.0, 0.45, "Energy"),
             Asset("b", "streetlight", 1, 0, 10.0, 0.55, SECTOR_TRANSPORT)],
            [Dependency("a", "b")],
        )
        assert bare.service_type_coverage()["edges_typed"] == 0.0

    def test_an_unknown_service_type_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="unknown service type"):
            Dependency("a", "b", service_type="elecrtic")  # typo

    def test_an_unknown_requirement_is_rejected_at_construction(self):
        with pytest.raises(ValueError, match="unknown service type"):
            Asset("a", "pump", 0, 0, 1.0, 0.3, "Water",
                  requires=frozenset({"steam"}))

    def test_the_pipeline_applies_it_and_reports_what_it_dropped(self):
        net = mixed_utility_graph()
        result = compare(
            net,
            RainfallEvent(name="t", depth_mm=80.0, duration_h=6.0,
                          soil_moisture=0.5),
            n_confidence_samples=20,
        )
        assert len(result.dropped_edges) == 1
        assert result.coverage["edges_typed"] == 1.0


class TestVoronoiServiceAreas:
    def test_every_asset_is_on_its_nearest_cabinet(self):
        """True by construction; the test guards the construction."""
        assets = valley(800)
        cabinets, deps = infer_cabinets(assets, lamps_per_cabinet=20)
        check = sa.compare_assignments(assets, deps, cabinets)
        assert check["share_not_nearest"] == 0.0

    def test_the_hilbert_runs_are_measurably_not_nearest(self):
        """The finding that moved the default.

        About a fifth of assets land on a cabinet that is not their nearest,
        because a Hilbert run is contiguous along a curve, not in the plane.
        """
        assets = valley(1600)
        cabinets, deps = infer_cabinets(
            assets, lamps_per_cabinet=20, method="hilbert"
        )
        check = sa.compare_assignments(assets, deps, cabinets)
        assert 0.10 < check["share_not_nearest"] < 0.35
        assert check["median_excess_distance"] > 0

    def test_every_asset_gets_exactly_one_cabinet(self):
        assets = valley(500)
        _, deps = infer_cabinets(assets, lamps_per_cabinet=25)
        assert sorted(d.downstream for d in deps) == sorted(a.id for a in assets)

    def test_published_seeds_raise_confidence(self):
        """A located cabinet is worth more than an invented one."""
        assets = valley(400)
        seeds = np.array([[500.0, 500.0], [1500.0, 500.0],
                          [500.0, 1500.0], [1500.0, 1500.0]])
        _, deps, report = sa.build_service_areas(assets, seeds=seeds)
        assert report["seeds"] == "published"
        assert all(d.confidence == sa.PUBLISHED_SEED_CONFIDENCE for d in deps)

        _, inferred, rep2 = sa.build_service_areas(assets, lamps_per_cabinet=100)
        assert rep2["seeds"] == "inferred"
        assert all(d.confidence < sa.PUBLISHED_SEED_CONFIDENCE for d in inferred)

    def test_a_published_seed_feeding_nothing_is_dropped(self):
        assets = valley(200, extent=100.0)
        far = np.array([[50.0, 50.0], [999_000.0, 999_000.0]])
        cabinets, _, report = sa.build_service_areas(assets, seeds=far)
        assert len(cabinets) == 1
        assert report["n_empty_seeds"] == 1

    def test_capacity_spread_is_reported_not_hidden(self):
        """Voronoi respects geometry, not electrical capacity."""
        _, _, report = sa.build_service_areas(valley(1000), lamps_per_cabinet=50)
        caps = report["assets_per_cabinet"]
        assert caps["min"] <= caps["median"] <= caps["p95"] <= caps["max"]

    def test_longitude_scaling_changes_the_partition(self):
        """A degree of longitude is shorter than a degree of latitude.

        Assigning in raw degrees stretches every cell east-west, so the two
        partitions must differ. If they stop differing, lon_scale has become
        a no-op again — which it silently was once before.
        """
        rng = np.random.default_rng(3)
        assets = [
            Asset(f"a{i}", "streetlight",
                  float(rng.uniform(2.34, 2.40)), float(rng.uniform(48.83, 48.86)),
                  30.0, 0.55, SECTOR_TRANSPORT)
            for i in range(600)
        ]
        _, flat = sa.build_service_areas(assets, lamps_per_cabinet=30,
                                         lon_scale=1.0)[:2]
        _, scaled = sa.build_service_areas(assets, lamps_per_cabinet=30,
                                           lon_scale=0.658)[:2]
        pairs_flat = {(d.upstream, d.downstream) for d in flat}
        pairs_scaled = {(d.upstream, d.downstream) for d in scaled}
        assert pairs_flat != pairs_scaled

    def test_empty_input(self):
        cabinets, deps, report = sa.build_service_areas([])
        assert cabinets == [] and deps == []
        assert report["n_cabinets"] == 0

    def test_kmeans_rejects_bad_shapes(self):
        with pytest.raises(ValueError, match=r"\(n, 2\)"):
            sa.kmeans_seeds(np.zeros((10, 3)), 2)
        with pytest.raises(ValueError, match="at least 1"):
            sa.kmeans_seeds(np.zeros((10, 2)), 0)

    def test_kmeans_with_k_at_or_above_n_returns_the_points(self):
        pts = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert len(sa.kmeans_seeds(pts, 5)) == 2

    def test_seeds_are_deterministic(self):
        pts = np.random.default_rng(1).uniform(0, 100, (300, 2))
        a = sa.kmeans_seeds(pts, 8, seed=42)
        b = sa.kmeans_seeds(pts, 8, seed=42)
        assert np.allclose(a, b)
