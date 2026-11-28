"""Tests for §4.4.2 normalisation.

Every case has an answer that can be worked out by hand from the published
formulas, which is the only way to be sure an implementation of a document
matches the document.
"""

import numpy as np
import pytest

from rbe_cascade.normalise import (
    Benchmarks,
    Direction,
    band,
    normalise_higher_is_better,
    normalise_lower_is_better,
    qualitative,
)


class TestPublishedFormulas:
    def test_equation_2_endpoints(self):
        # Higher is better: x_max is optimal (0), x_min is critical (1).
        assert normalise_higher_is_better(100.0, 0.0, 100.0) == 0.0
        assert normalise_higher_is_better(0.0, 0.0, 100.0) == 1.0

    def test_equation_2_midpoint(self):
        assert normalise_higher_is_better(50.0, 0.0, 100.0) == pytest.approx(0.5)

    def test_equation_3_endpoints(self):
        # Lower is better: x_min is optimal (0), x_max is critical (1).
        assert normalise_lower_is_better(0.0, 0.0, 100.0) == 0.0
        assert normalise_lower_is_better(100.0, 0.0, 100.0) == 1.0

    def test_equation_3_midpoint(self):
        assert normalise_lower_is_better(25.0, 0.0, 100.0) == pytest.approx(0.25)

    def test_values_beyond_benchmarks_are_capped(self):
        # §4.4.2: values outside the interval are allocated to the bound.
        assert normalise_lower_is_better(500.0, 0.0, 100.0) == 1.0
        assert normalise_lower_is_better(-5.0, 0.0, 100.0) == 0.0
        assert normalise_higher_is_better(500.0, 0.0, 100.0) == 0.0

    def test_xmax_must_exceed_xmin(self):
        with pytest.raises(ValueError, match="must be greater"):
            normalise_lower_is_better(1.0, 10.0, 10.0)


class TestBenchmarks:
    @pytest.mark.parametrize("x", [0.0, 12.5, 33.0, 50.0, 99.9, 100.0])
    def test_matches_equation_2_for_higher_is_better(self, x):
        b = Benchmarks(optimal=100.0, critical=0.0)
        assert b.direction is Direction.HIGHER_IS_BETTER
        assert b.normalise(x) == pytest.approx(
            normalise_higher_is_better(x, x_min=0.0, x_max=100.0)
        )

    @pytest.mark.parametrize("x", [0.0, 12.5, 33.0, 50.0, 99.9, 100.0])
    def test_matches_equation_3_for_lower_is_better(self, x):
        b = Benchmarks(optimal=0.0, critical=100.0)
        assert b.direction is Direction.LOWER_IS_BETTER
        assert b.normalise(x) == pytest.approx(
            normalise_lower_is_better(x, x_min=0.0, x_max=100.0)
        )

    def test_negative_benchmark_range_works(self):
        # Temperature-like indicators cross zero; nothing should assume
        # positive benchmarks.
        b = Benchmarks(optimal=-10.0, critical=40.0)
        assert b.normalise(-10.0) == 0.0
        assert b.normalise(15.0) == pytest.approx(0.5)
        assert b.normalise(40.0) == 1.0

    def test_equal_benchmarks_rejected(self):
        with pytest.raises(ValueError, match="must differ"):
            Benchmarks(optimal=5.0, critical=5.0, name="nonsense")

    def test_vectorised(self):
        b = Benchmarks(optimal=0.0, critical=10.0)
        out = b.normalise(np.array([0.0, 5.0, 10.0, 99.0]))
        assert np.allclose(out, [0.0, 0.5, 1.0, 1.0])


class TestQualitative:
    def test_table_2_scores(self):
        assert qualitative("optimal") == 0.1
        assert qualitative("rather_positive") == 0.3
        assert qualitative("neutral") == 0.5
        assert qualitative("rather_negative") == 0.7
        assert qualitative("critical") == 0.9

    def test_scores_are_midpoints_of_the_table_1_bands(self):
        # The published text states this relationship; if either table were
        # transcribed wrongly this would catch it.
        for level, score in (
            ("optimal", 0.1), ("rather_positive", 0.3), ("neutral", 0.5),
            ("rather_negative", 0.7), ("critical", 0.9),
        ):
            lower = round(score - 0.1, 10)
            upper = round(score + 0.1, 10)
            assert qualitative(level) == pytest.approx((lower + upper) / 2)

    def test_unknown_level_rejected(self):
        with pytest.raises(ValueError, match="unknown qualitative level"):
            qualitative("quite bad")


class TestBands:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (0.0, "Optimal"), (0.2, "Optimal"),
            (0.21, "Rather positive"), (0.4, "Rather positive"),
            (0.5, "Neutral"), (0.6, "Neutral"),
            (0.75, "Rather negative"), (0.8, "Rather negative"),
            (0.9, "Critical"), (1.0, "Critical"),
        ],
    )
    def test_table_1_boundaries(self, value, expected):
        assert band(value) == expected

    def test_out_of_range_rejected(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            band(1.5)
