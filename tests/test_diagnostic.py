"""Tests for the inert-cascade detector.

The failure it catches is the dangerous kind: every cascade figure equals
the published method, every delta is zero, and the output reads as a
finding that dependency does not matter. It happened on the first real
Paris run, because inferred cabinets sat above the flood. The detector
exists so it says so instead.
"""

import numpy as np
import pytest

from rbe_cascade.hydrology import RainfallEvent
from rbe_cascade.network import Asset, AssetNetwork, Dependency
from rbe_cascade.pipeline import compare
from rbe_cascade.synthetic import SECTOR_ENERGY, SECTOR_TRANSPORT, build_city


def two_tier(cabinet_elevation: float) -> AssetNetwork:
    """One cabinet feeding ten lamps, with the cabinet's height a parameter."""
    lamps = [
        Asset(f"l{i}", "streetlight", float(i * 40), 0.0, 30.0, 0.55,
              SECTOR_TRANSPORT)
        for i in range(10)
    ]
    cabinet = Asset("cab", "feeder_cabinet", 180.0, 40.0, cabinet_elevation,
                    0.25, SECTOR_ENERGY)
    deps = [Dependency("cab", lamp.id, 1.0, 0.45) for lamp in lamps]
    return AssetNetwork(assets=lamps + [cabinet], dependencies=deps)


EVENT = RainfallEvent("test", 90.0, 6.0, 0.85)


class TestInertDetection:
    def test_reports_inert_when_the_cabinet_is_above_the_flood(self):
        # The real Paris failure, reduced: the only upstream asset sits well
        # above every lamp, so nothing can propagate.
        result = compare(two_tier(80.0), EVENT, n_confidence_samples=20)
        message = result.cascade_diagnostic(two_tier(80.0))
        assert message is not None
        assert "INERT" in message
        assert "not a finding" in message

    def test_silent_when_the_cascade_works(self):
        net = two_tier(29.5)  # below the lamps, so it floods first
        result = compare(net, EVENT, n_confidence_samples=20)
        assert result.cascade_diagnostic(net) is None

    def test_reports_a_network_with_no_dependencies(self):
        net = AssetNetwork(
            assets=[Asset("a", "streetlight", 0.0, 0.0, 30.0, 0.55,
                          SECTOR_TRANSPORT)],
            dependencies=[],
        )
        result = compare(net, EVENT, n_confidence_samples=10)
        message = result.cascade_diagnostic(net)
        assert message is not None
        assert "no dependencies" in message

    def test_names_the_kinds_on_each_side(self):
        net = two_tier(80.0)
        result = compare(net, EVENT, n_confidence_samples=20)
        message = result.cascade_diagnostic(net)
        assert "feeder_cabinet" in message   # upstream kind present
        assert "streetlight" in message      # kind in the footprint

    def test_inert_means_the_deltas_really_are_zero(self):
        # Ties the detector to the symptom it explains: when it fires, the
        # comparison table is all zeros, so the message is the only signal.
        net = two_tier(80.0)
        result = compare(net, EVENT, n_confidence_samples=20)
        assert result.cascade_diagnostic(net) is not None
        assert all(
            row["absolute_change"] == pytest.approx(0.0)
            for row in result.table()
        )

    def test_the_synthetic_city_is_not_inert(self):
        # A regression guard on the shipped demonstration.
        city = build_city()
        event = RainfallEvent("62 mm / 6 h", 62.0, 6.0, 0.82)
        result = compare(city, event, n_confidence_samples=20)
        assert result.cascade_diagnostic(city) is None
        overall = [r for r in result.table() if r["entity"] == "OVERALL"][0]
        assert overall["absolute_change"] > 0.01


class TestDeferredElevation:
    def test_defer_leaves_cabinet_elevation_for_lookup(self):
        from rbe_cascade.paris import infer_cabinets

        lamps = [
            Asset(f"l{i}", "streetlight", float(i), 0.0, 30.0 + i, 0.55,
                  SECTOR_TRANSPORT)
            for i in range(10)
        ]
        deferred, _ = infer_cabinets(lamps, lamps_per_cabinet=10,
                                     defer_elevation=True)
        derived, _ = infer_cabinets(lamps, lamps_per_cabinet=10,
                                    defer_elevation=False)
        assert deferred[0].elevation == 0.0
        assert derived[0].elevation > 0.0

    def test_longitude_scaling_changes_the_grouping(self):
        """Why lon_scale exists.

        A degree of longitude is about 0.66 of a degree of latitude at the
        latitude of Paris. Sorting raw degrees stretches every group
        east-west; scaling makes the grouping isotropic in ground distance.
        """
        import math

        from rbe_cascade.paris import infer_cabinets

        rng = np.random.default_rng(1)
        lamps = [
            Asset(f"l{i}", "streetlight", float(rng.uniform(2.34, 2.40)),
                  float(rng.uniform(48.83, 48.86)), 30.0, 0.55, SECTOR_TRANSPORT)
            for i in range(180)
        ]
        unscaled, _ = infer_cabinets(lamps, lamps_per_cabinet=60)
        scaled, _ = infer_cabinets(lamps, lamps_per_cabinet=60,
                                   lon_scale=math.cos(math.radians(48.845)))
        assert [c.x for c in unscaled] != [c.x for c in scaled]
