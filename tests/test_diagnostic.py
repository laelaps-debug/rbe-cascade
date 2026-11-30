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


class TestActivationCriterion:
    """The predictive check from docs/ACTIVATION_PLAN.md.

    The cascade activates iff some asset with downstream dependents is
    submerged. With inferred cabinets that reduces to the lowest cabinet's
    elevation against the flood level — computable before any model run, and
    the gate the plan puts on every attempt.
    """

    @staticmethod
    def _grouped(n_assets, group_size, seed=0, extent=2000.0):
        import numpy as np

        from rbe_cascade.paris import infer_cabinets

        rng = np.random.default_rng(seed)
        x = rng.uniform(0, extent, n_assets)
        y = rng.uniform(0, extent, n_assets)
        across = np.abs(y - extent / 2) / (extent / 2)
        z = 26.0 + 12.0 * across**1.6 + rng.normal(0, 0.3, n_assets)
        assets = [
            Asset(f"a{i}", "streetlight", float(x[i]), float(y[i]),
                  float(z[i]), 0.55, SECTOR_TRANSPORT)
            for i in range(n_assets)
        ]
        cabinets, deps = infer_cabinets(assets, lamps_per_cabinet=group_size)
        return assets, cabinets, deps, z

    def test_more_groups_put_the_lowest_cabinet_lower(self):
        """The measurement the plan's requirement table rests on."""
        import numpy as np

        percentiles = []
        for group_size in (60, 40, 20):
            _, cabinets, _, z = self._grouped(1200, group_size)
            lowest = min(c.elevation for c in cabinets)
            percentiles.append(float((z < lowest).mean()))
        # Smaller groups -> more cabinets -> lowest one sits further down.
        assert percentiles[0] > percentiles[1] > percentiles[2]

    def test_group_count_matters_and_spatial_extent_does_not(self):
        """Hilbert ordering is scale-invariant, so extent cannot matter.

        This is why the Paris run was inert for a reason unrelated to the
        size of the bounding box, and why 'fetch a smaller area' alone would
        not have fixed it.
        """
        import numpy as np

        out = []
        for extent in (1000.0, 4800.0):
            _, cabinets, _, z = self._grouped(400, 60, extent=extent)
            lowest = min(c.elevation for c in cabinets)
            out.append(float((z < lowest).mean()))
        assert out[0] == pytest.approx(out[1], abs=1e-9)

    def test_the_paris_configuration_fails_the_criterion(self):
        """400 assets at 60 per group, flood covering 3.2%: inert.

        A regression guard on the diagnosis itself. If a change to
        infer_cabinets ever made this pass, the explanation in the plan
        would be wrong and would need rewriting.
        """
        import numpy as np

        _, cabinets, _, z = self._grouped(400, 60)
        lowest = min(c.elevation for c in cabinets)
        flood_level = float(np.percentile(z, 3.2))
        assert lowest > flood_level

    def test_the_planned_configuration_meets_the_criterion(self):
        """1600 assets at 20 per group, flood covering 15%: activates."""
        import numpy as np

        _, cabinets, _, z = self._grouped(1600, 20)
        lowest = min(c.elevation for c in cabinets)
        flood_level = float(np.percentile(z, 15.0))
        assert lowest < flood_level

    def test_a_network_meeting_the_criterion_actually_propagates(self):
        """Close the loop: the predictive check implies real activation."""
        import numpy as np

        from rbe_cascade.network import AssetNetwork, propagate

        assets, cabinets, deps, z = self._grouped(1600, 20)
        net = AssetNetwork(assets=assets + cabinets, dependencies=deps)
        flood_level = float(np.percentile(z, 15.0))

        direct = np.array([
            1.0 if a.elevation <= flood_level else 0.0 for a in net.assets
        ])
        out = propagate(net, direct)
        assert out.converged
        assert out.cascade_contribution.sum() > 0
        # Assets dry but out of service — the claim the extension rests on.
        dry = np.array([a.elevation > flood_level for a in net.assets])
        assert int((dry & (out.cascade_contribution > 0.25)).sum()) > 0
