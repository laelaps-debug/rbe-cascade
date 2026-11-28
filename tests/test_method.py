"""Tests for the published RBE Method equations (§4.4-4.7)."""

import pytest

from rbe_cascade.method import (
    Assessment,
    Issue,
    MacroCategory,
    RiskCategory,
    WeightedIndicator,
    aggregate_weighted,
    cross_hazard_value,
    equal_weights,
    geometric_sensitivity,
    relative_response_effectiveness,
    residual_risk,
    response_effectiveness,
    risk_value,
)


def ind(name, value, weight):
    return WeightedIndicator(name, value, weight)


class TestWeights:
    def test_equal_weights_sum_to_exactly_one(self):
        # 1/3 + 1/3 + 1/3 != 1 in binary floating point; the helper must
        # absorb the residual or every default-weighted aggregation fails.
        for n in range(1, 50):
            assert sum(equal_weights(n)) == 1.0

    def test_aggregation_rejects_weights_that_miss_one(self):
        with pytest.raises(ValueError, match="must sum to 1"):
            aggregate_weighted([ind("a", 0.5, 0.4), ind("b", 0.5, 0.4)])

    def test_aggregation_rejects_empty(self):
        with pytest.raises(ValueError, match="empty"):
            aggregate_weighted([])

    def test_indicator_value_must_be_normalised(self):
        with pytest.raises(ValueError, match=r"normalised to \[0, 1\]"):
            ind("bad", 1.4, 1.0)


class TestEquations456:
    def test_weighted_sum(self):
        # 0.8*0.25 + 0.4*0.75 = 0.2 + 0.3
        got = aggregate_weighted([ind("a", 0.8, 0.25), ind("b", 0.4, 0.75)])
        assert got == pytest.approx(0.5)

    def test_single_indicator_passes_through(self):
        assert aggregate_weighted([ind("only", 0.37, 1.0)]) == pytest.approx(0.37)

    def test_zero_weight_indicator_is_ignored(self):
        got = aggregate_weighted([ind("a", 1.0, 0.0), ind("b", 0.2, 1.0)])
        assert got == pytest.approx(0.2)


class TestEquation7:
    def test_equal_components_give_that_value(self):
        assert risk_value(0.6, 0.6, 0.6) == pytest.approx(0.6)

    def test_zero_in_any_component_gives_zero_risk(self):
        # The published note: a geometric mean is used precisely so that an
        # absent element or an impossible hazard produces no risk.
        assert risk_value(0.0, 0.9, 0.9) == 0.0
        assert risk_value(0.9, 0.0, 0.9) == 0.0
        assert risk_value(0.9, 0.9, 0.0) == 0.0

    def test_known_geometric_mean(self):
        # (0.5 * 0.2 * 0.8) ** (1/3)
        assert risk_value(0.5, 0.2, 0.8) == pytest.approx(0.08 ** (1 / 3))

    def test_geometric_mean_is_below_arithmetic(self):
        h, e, v = 0.9, 0.1, 0.5
        assert risk_value(h, e, v) < (h + e + v) / 3

    def test_custom_weights_must_sum_to_one(self):
        with pytest.raises(ValueError, match="must sum to 1"):
            risk_value(0.5, 0.5, 0.5, weights=(0.5, 0.5, 0.5))

    def test_weighting_shifts_the_result_towards_the_weighted_component(self):
        hazard_heavy = risk_value(0.9, 0.1, 0.1, weights=(0.8, 0.1, 0.1))
        equal = risk_value(0.9, 0.1, 0.1)
        assert hazard_heavy > equal

    def test_zero_weighted_component_cannot_zero_the_result(self):
        # A component given no weight is out of the assessment, so a zero
        # there must not collapse the Risk Value.
        assert risk_value(0.0, 0.5, 0.5, weights=(0.0, 0.5, 0.5)) > 0

    def test_component_must_be_normalised(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            risk_value(1.2, 0.5, 0.5)


class TestHierarchy:
    @pytest.fixture
    def assessment(self):
        rc1 = RiskCategory("A1.1", "lamps", [ind("e", 0.6, 1.0)], [ind("v", 0.5, 1.0)],
                           weight=0.5)
        rc2 = RiskCategory("A1.2", "signals", [ind("e", 0.4, 1.0)], [ind("v", 0.8, 1.0)],
                           weight=0.5)
        mc = MacroCategory("Transport", [rc1, rc2], weight=1.0)
        issue = Issue("B. Flood", [ind("rain", 0.7, 1.0)], [mc], weight=1.0)
        return Assessment("test", [issue])

    def test_hazard_value_shared_across_the_issue(self, assessment):
        assert assessment.issues[0].hazard_value() == pytest.approx(0.7)

    def test_equation_8_is_the_mean_of_its_risk_categories(self, assessment):
        issue = assessment.issues[0]
        hv = issue.hazard_value()
        mc = issue.macro_categories[0]
        expected = 0.5 * mc.risk_categories[0].risk_value(hv) + 0.5 * (
            mc.risk_categories[1].risk_value(hv)
        )
        assert mc.risk_value(hv) == pytest.approx(expected)

    def test_single_macro_category_passes_through_to_the_issue(self, assessment):
        issue = assessment.issues[0]
        assert issue.risk_value() == pytest.approx(
            issue.macro_categories[0].risk_value(issue.hazard_value())
        )

    def test_overall_equals_the_single_issue(self, assessment):
        assert assessment.overall_risk_value() == pytest.approx(
            assessment.issues[0].risk_value()
        )

    def test_disaggregated_covers_every_level(self, assessment):
        keys = assessment.disaggregated()
        assert "OVERALL" in keys
        assert "B. Flood" in keys
        assert "B. Flood/Transport" in keys
        assert "B. Flood/Transport/A1.1" in keys
        assert "B. Flood/Transport/A1.2" in keys

    def test_aggregation_hides_a_critical_risk_category(self, assessment):
        # §4.4.3.8 warns that aggregation lets low values compensate for high
        # ones. Pin that behaviour, because the cascade analysis depends on
        # it being real rather than rhetorical.
        issue = assessment.issues[0]
        mc = issue.macro_categories[0]
        mc.risk_categories[0].vulnerability_indicators = [ind("v", 1.0, 1.0)]
        mc.risk_categories[1].vulnerability_indicators = [ind("v", 0.01, 1.0)]
        hv = issue.hazard_value()
        worst = max(rc.risk_value(hv) for rc in mc.risk_categories)
        assert mc.risk_value(hv) < worst


class TestCrossHazard:
    def test_equations_11_and_12_default_to_equal_weights(self):
        got = cross_hazard_value({"flood": 0.4, "heat": 0.8})
        assert got == pytest.approx(0.6)

    def test_explicit_weights(self):
        got = cross_hazard_value(
            {"flood": 0.4, "heat": 0.8}, weights={"flood": 0.75, "heat": 0.25}
        )
        assert got == pytest.approx(0.5)


class TestResponseEffectiveness:
    def test_equation_14_positive_means_risk_fell(self):
        assert response_effectiveness(0.6, 0.4) == pytest.approx(0.2)

    def test_negative_means_risk_rose(self):
        assert response_effectiveness(0.4, 0.6) == pytest.approx(-0.2)

    def test_equation_18_as_percentage_of_baseline(self):
        assert relative_response_effectiveness(0.8, 0.2) == pytest.approx(75.0)

    def test_equation_18_undefined_at_zero_baseline(self):
        with pytest.raises(ValueError, match="zero baseline"):
            relative_response_effectiveness(0.0, 0.0)

    def test_equal_absolute_reductions_differ_in_relative_terms(self):
        # The reason §4.7.3.2 defines a relative measure at all.
        assert relative_response_effectiveness(0.10, 0.05) > (
            relative_response_effectiveness(0.90, 0.85)
        )

    def test_equation_19_residual_is_the_value_at_t1(self):
        assert residual_risk(0.33) == pytest.approx(0.33)

    def test_equation_20_decomposition_holds(self):
        # RV(t0) = RE + residual
        rv_t0, rv_t1 = 0.72, 0.31
        assert response_effectiveness(rv_t0, rv_t1) + residual_risk(rv_t1) == (
            pytest.approx(rv_t0)
        )


class TestSensitivity:
    def test_smallest_component_has_the_largest_derivative(self):
        s = geometric_sensitivity(0.9, 0.1, 0.5)
        assert s["exposure"] > s["vulnerability"] > s["hazard"]

    def test_zero_component_is_infinitely_sensitive(self):
        assert geometric_sensitivity(0.0, 0.5, 0.5)["hazard"] == float("inf")
