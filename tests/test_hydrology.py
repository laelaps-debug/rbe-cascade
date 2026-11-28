"""Tests for the antecedent-moisture, runoff and exposure layer."""

import numpy as np
import pytest

from rbe_cascade.hydrology import (
    RainfallEvent,
    conditioned_curve_number,
    curve_number_dry,
    curve_number_wet,
    direct_failure_probability,
    flood_field,
    hazard_value,
    runoff_depth_mm,
    runoff_fraction,
    sector_exposure,
)
from rbe_cascade.synthetic import build_city


@pytest.fixture(scope="module")
def city():
    return build_city(seed=7)


class TestRainfallEvent:
    def test_soil_moisture_must_be_a_fraction(self):
        with pytest.raises(ValueError, match="saturation fraction"):
            RainfallEvent("x", 50.0, 6.0, soil_moisture=1.4)

    def test_duration_must_be_positive(self):
        with pytest.raises(ValueError, match="duration"):
            RainfallEvent("x", 50.0, 0.0, 0.5)

    def test_intensity(self):
        assert RainfallEvent("x", 60.0, 4.0, 0.5).intensity_mm_per_h == 15.0


class TestCurveNumber:
    def test_dry_is_lower_and_wet_is_higher_than_average(self):
        assert curve_number_dry(80.0) < 80.0 < curve_number_wet(80.0)

    def test_mid_moisture_reproduces_the_amc2_value(self):
        # The conditioned model must reduce to the standard one at the
        # midpoint, or it is not an extension of it.
        assert conditioned_curve_number(80.0, 0.5) == pytest.approx(80.0)

    def test_endpoints_reach_the_standard_amc1_and_amc3_values(self):
        assert conditioned_curve_number(80.0, 0.0) == pytest.approx(
            curve_number_dry(80.0)
        )
        assert conditioned_curve_number(80.0, 1.0) == pytest.approx(
            curve_number_wet(80.0)
        )

    def test_monotone_in_soil_moisture(self):
        values = [conditioned_curve_number(75.0, sm) for sm in np.linspace(0, 1, 40)]
        assert all(b >= a - 1e-12 for a, b in zip(values, values[1:]))

    def test_invalid_curve_number_rejected(self):
        with pytest.raises(ValueError, match="curve number"):
            conditioned_curve_number(0.0, 0.5)


class TestRunoff:
    def test_small_rainfall_is_entirely_absorbed(self):
        # Below the initial abstraction there is no direct runoff at all.
        assert runoff_depth_mm(1.0, 70.0) == 0.0

    def test_runoff_never_exceeds_rainfall(self):
        for p in (5, 20, 60, 150, 400):
            assert runoff_depth_mm(p, 85.0) <= p

    def test_monotone_in_rainfall(self):
        values = [runoff_depth_mm(p, 80.0) for p in range(0, 300, 10)]
        assert all(b >= a for a, b in zip(values, values[1:]))

    def test_higher_curve_number_sheds_more(self):
        assert runoff_depth_mm(60.0, 90.0) > runoff_depth_mm(60.0, 70.0)

    def test_saturated_ground_sheds_more_of_the_same_storm(self):
        # The claim the whole hydrology layer exists to support.
        dry = RainfallEvent("dry", 62.0, 6.0, soil_moisture=0.1)
        wet = RainfallEvent("wet", 62.0, 6.0, soil_moisture=0.9)
        assert runoff_fraction(wet, 80.0) > runoff_fraction(dry, 80.0)

    def test_zero_rainfall_gives_zero_fraction(self):
        assert runoff_fraction(RainfallEvent("none", 0.0, 1.0, 0.5), 80.0) == 0.0


class TestFloodField:
    def test_wetter_antecedent_floods_more_assets(self, city):
        dry = flood_field(city, RainfallEvent("d", 62.0, 6.0, 0.1))
        wet = flood_field(city, RainfallEvent("w", 62.0, 6.0, 0.9))
        assert wet.wet_mask.sum() > dry.wet_mask.sum()
        assert wet.water_level_m > dry.water_level_m

    def test_no_rain_floods_nothing(self, city):
        field = flood_field(city, RainfallEvent("none", 0.0, 1.0, 0.9))
        assert field.wet_mask.sum() == 0

    def test_depths_are_never_negative(self, city):
        field = flood_field(city, RainfallEvent("x", 80.0, 6.0, 0.6))
        assert np.all(field.depths_m >= 0.0)

    def test_low_lying_assets_flood_first(self, city):
        field = flood_field(city, RainfallEvent("x", 50.0, 6.0, 0.7))
        elevations = np.array([a.elevation for a in city.assets])
        if field.wet_mask.any() and (~field.wet_mask).any():
            assert elevations[field.wet_mask].max() <= (
                elevations[~field.wet_mask].min() + 1e-9
            )

    def test_larger_contributing_catchment_deepens_the_flood(self, city):
        event = RainfallEvent("x", 62.0, 6.0, 0.8)
        small = flood_field(city, event, catchment_area_m2=4.0e6)
        large = flood_field(city, event, catchment_area_m2=2.4e7)
        assert large.water_level_m > small.water_level_m


class TestFailureProbability:
    def test_a_dry_asset_cannot_fail_by_submersion(self, city):
        # A plain logistic returns several percent at zero depth. Summed over
        # a few hundred assets that is a large phantom loss, and it puts
        # assets nowhere near the water into the criticality ranking.
        field = flood_field(city, RainfallEvent("x", 62.0, 6.0, 0.8))
        d = direct_failure_probability(city, field)
        assert np.all(d[~field.wet_mask] == 0.0)

    def test_probability_rises_with_depth(self, city):
        shallow = flood_field(city, RainfallEvent("a", 40.0, 6.0, 0.5))
        deep = flood_field(city, RainfallEvent("b", 140.0, 6.0, 0.9))
        assert (
            direct_failure_probability(city, deep).sum()
            > direct_failure_probability(city, shallow).sum()
        )

    def test_bounded_in_unit_interval(self, city):
        field = flood_field(city, RainfallEvent("x", 300.0, 6.0, 0.95))
        d = direct_failure_probability(city, field)
        assert np.all((d >= 0.0) & (d <= 1.0))

    def test_steeper_curve_admits_less_uncertainty(self, city):
        field = flood_field(city, RainfallEvent("x", 62.0, 6.0, 0.8))
        soft = direct_failure_probability(city, field, steepness=2.0)
        hard = direct_failure_probability(city, field, steepness=60.0)
        # A hard threshold pushes values towards 0 or 1; a soft one leaves
        # more of them in between.
        assert np.sum((hard > 0.05) & (hard < 0.95)) <= (
            np.sum((soft > 0.05) & (soft < 0.95))
        )


class TestExposureAndHazard:
    def test_sector_exposure_is_a_share(self, city):
        field = flood_field(city, RainfallEvent("x", 62.0, 6.0, 0.8))
        for sector, value in sector_exposure(city, field).items():
            assert 0.0 <= value <= 1.0, sector

    def test_sector_exposure_rises_with_antecedent_moisture(self, city):
        dry = sector_exposure(city, flood_field(city,
                                                RainfallEvent("d", 62.0, 6.0, 0.1)))
        wet = sector_exposure(city, flood_field(city,
                                                RainfallEvent("w", 62.0, 6.0, 0.9)))
        assert sum(wet.values()) > sum(dry.values())

    def test_hazard_value_is_normalised(self, city):
        for mm in (0.0, 40.0, 120.0, 600.0):
            field = flood_field(city, RainfallEvent("x", mm, 6.0, 0.7))
            assert 0.0 <= hazard_value(field) <= 1.0

    def test_hazard_value_rises_with_runoff(self, city):
        low = hazard_value(flood_field(city, RainfallEvent("a", 30.0, 6.0, 0.4)))
        high = hazard_value(flood_field(city, RainfallEvent("b", 120.0, 6.0, 0.9)))
        assert high > low
