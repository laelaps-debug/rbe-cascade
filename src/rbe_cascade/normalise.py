"""Normalisation, exactly as specified in CWA 18284:2026 §4.4.2.

Indicators in the RBE Method arrive in whatever units they are measured in --
millimetres of rainfall, counts of exposed units, percentages of surface area,
categorical judgements. None of them can be aggregated until they are on one
dimensionless scale. §4.4.2 puts that scale at [0, 1], where 0 is the optimal
condition and 1 the critical one.

Two formulas are published, selected by the indicator's direction of
performance. They are implemented here separately and literally, so that each
can be checked line by line against the text, and `normalise` provides the
single form both reduce to.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Direction(str, Enum):
    """Direction of performance of an indicator (§4.4.2)."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


#: Five-level rating scheme for qualitative indicators (§4.4.2, Table 2).
#: The scores are the midpoints of the Table 1 normalisation classes.
QUALITATIVE_SCORES: dict[str, float] = {
    "optimal": 0.1,
    "rather_positive": 0.3,
    "neutral": 0.5,
    "rather_negative": 0.7,
    "critical": 0.9,
}

#: Interpretation bands for a normalised value (§4.4.2, Table 1).
#: Each entry is (upper_bound_inclusive, label); bands are left-open above 0.2.
NORMALISATION_BANDS: tuple[tuple[float, str], ...] = (
    (0.2, "Optimal"),
    (0.4, "Rather positive"),
    (0.6, "Neutral"),
    (0.8, "Rather negative"),
    (1.0, "Critical"),
)


def band(value: float) -> str:
    """Label a normalised value using the Table 1 bands.

    Raises:
        ValueError: if `value` is outside [0, 1], which should be impossible
            after normalisation and therefore indicates a bug upstream rather
            than a condition to paper over.
    """
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"normalised values live in [0, 1], got {value}")
    for upper, label in NORMALISATION_BANDS:
        if value <= upper:
            return label
    return NORMALISATION_BANDS[-1][1]  # pragma: no cover - unreachable


def normalise_higher_is_better(x: float, x_min: float, x_max: float) -> float:
    """Equation (2). `x_max` is the optimal value, `x_min` the critical one.

    Note the benchmark naming in the published text: for a "higher is better"
    indicator the OPTIMAL benchmark is x_max (scoring 0) and the CRITICAL
    benchmark is x_min (scoring 1). The names refer to position on the number
    line, not to desirability.
    """
    _check_benchmarks(x_min, x_max)
    return _clip((x_max - x) / (x_max - x_min))


def normalise_lower_is_better(x: float, x_min: float, x_max: float) -> float:
    """Equation (3). `x_min` is the optimal value, `x_max` the critical one."""
    _check_benchmarks(x_min, x_max)
    return _clip((x - x_min) / (x_max - x_min))


@dataclass(frozen=True)
class Benchmarks:
    """The benchmark pair for one indicator, set during contextualisation.

    Stored as (optimal, critical) rather than (min, max) because that is what
    the pair means, and because stating it this way makes the direction of
    performance implicit in the values: `optimal > critical` is a
    higher-is-better indicator. §5.2.7 assigns benchmark-setting to the
    contextualisation process, so these are properties of a local tool, never
    of the method.
    """

    optimal: float
    critical: float
    name: str = ""

    def __post_init__(self) -> None:
        if self.optimal == self.critical:
            raise ValueError(
                f"benchmarks for {self.name or 'indicator'} must differ; "
                f"both are {self.optimal}"
            )

    @property
    def direction(self) -> Direction:
        return (
            Direction.HIGHER_IS_BETTER
            if self.optimal > self.critical
            else Direction.LOWER_IS_BETTER
        )

    def normalise(self, x: float | np.ndarray) -> float | np.ndarray:
        """Normalise to [0, 1] with 0 optimal and 1 critical.

        Both published formulas reduce to this single expression once the
        benchmarks are named by role instead of by position; the equivalence is
        asserted in the test suite against equations (2) and (3) directly.
        Values beyond either benchmark are capped, as §4.4.2 requires.
        """
        return _clip((x - self.optimal) / (self.critical - self.optimal))


def qualitative(level: str) -> float:
    """Score a categorical indicator using the Table 2 five-level scheme."""
    try:
        return QUALITATIVE_SCORES[level]
    except KeyError:
        raise ValueError(
            f"unknown qualitative level {level!r}; "
            f"expected one of {sorted(QUALITATIVE_SCORES)}"
        ) from None


def _check_benchmarks(x_min: float, x_max: float) -> None:
    # §4.4.2: "xmax shall be greater than xmin", for both formulas.
    if not x_max > x_min:
        raise ValueError(f"x_max ({x_max}) must be greater than x_min ({x_min})")


def _clip(value):
    result = np.clip(value, 0.0, 1.0)
    return float(result) if np.ndim(result) == 0 else result
