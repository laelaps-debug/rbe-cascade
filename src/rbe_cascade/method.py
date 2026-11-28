"""The RBE Method calculation, as published in CWA 18284:2026 §4.4-4.7.

This module is a faithful implementation of the published equations and
nothing else. Every public function names the clause and equation number it
implements, so that each can be checked against the document. The cascade
extension proposed in this repository lives in `network.py` and does not
touch anything here -- it enters the method as an ordinary normalised
indicator, which is the whole point of proposing it that way.

The assessment hierarchy (§4.3.2) has five levels: Issues (one per hazard),
Macro Categories (Urban Sectors in RNTool, Building System Domains in
RBTool), Risk Categories (one hazard against one exposed element), Criteria
and Indicators.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WEIGHT_SUM_TOLERANCE = 1e-9


@dataclass(frozen=True)
class WeightedIndicator:
    """One normalised indicator and its weight within a component value.

    `value` is already on [0, 1]; normalisation happens in `normalise.py`
    before anything reaches this module.
    """

    name: str
    value: float
    weight: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(
                f"indicator {self.name!r} must be normalised to [0, 1], "
                f"got {self.value}"
            )
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(
                f"weight for {self.name!r} must lie in [0, 1], got {self.weight}"
            )


def aggregate_weighted(items: list[WeightedIndicator]) -> float:
    """Weighted sum of normalised values, with weights summing to 1.

    This single operation implements equations (4), (5) and (6) -- the Hazard,
    Exposure and Vulnerability Values -- and also (8), (9), (10), (11) and
    (12), where the method aggregates child Risk Values up the hierarchy. The
    published text calls the first group weighted sums and the second weighted
    means; because the weights are constrained to sum to 1 in both cases, they
    are the same arithmetic, and keeping one implementation means there is one
    place for the weight constraint to be enforced.
    """
    if not items:
        raise ValueError("cannot aggregate an empty set of indicators")
    total = sum(item.weight for item in items)
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(
            f"weights must sum to 1 (§4.4.3.2); got {total:.12g} across "
            f"{len(items)} items: {[i.name for i in items]}"
        )
    return float(sum(item.value * item.weight for item in items))


def equal_weights(n: int) -> list[float]:
    """n weights summing to exactly 1, for the default equal-weighting case.

    Dividing 1/n and repeating it does not generally sum to 1 in binary
    floating point (n = 3 being the case the method itself defaults to), and
    `aggregate_weighted` rejects weights that miss the constraint. The
    residual is pushed onto the last weight.
    """
    if n < 1:
        raise ValueError(f"need at least one weight, got {n}")
    w = [1.0 / n] * n
    w[-1] = 1.0 - sum(w[:-1])
    return w


def risk_value(
    hazard: float,
    exposure: float,
    vulnerability: float,
    weights: tuple[float, float, float] | None = None,
) -> float:
    """Equation (7): Risk Value of a Risk Category.

    A weighted geometric mean of the three risk components, rather than an
    arithmetic one, so that a zero in any component gives zero risk: an
    element that is absent, or a hazard that does not occur, produces no risk
    however severe the other two components are. The published note states
    this property explicitly.

    §4.4.3.5 defaults the weights to 1/3 each and requires any departure to be
    documented and justified.
    """
    w_hv, w_ev, w_vv = weights if weights is not None else tuple(equal_weights(3))
    for name, value in (
        ("hazard", hazard),
        ("exposure", exposure),
        ("vulnerability", vulnerability),
    ):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} value must lie in [0, 1], got {value}")
    total = w_hv + w_ev + w_vv
    if abs(total - 1.0) > WEIGHT_SUM_TOLERANCE:
        raise ValueError(f"component weights must sum to 1, got {total:.12g}")

    # 0 ** 0 is 1 in IEEE arithmetic, which would turn a zero component into a
    # no-op whenever its weight is zero. That is the correct reading: a
    # component given no weight cannot drive the result to zero.
    return float(
        (hazard**w_hv) * (exposure**w_ev) * (vulnerability**w_vv)
    )


@dataclass
class RiskCategory:
    """A hazard against one exposed element (§3.22).

    Attributes:
        name: Identifier, conventionally hierarchical (e.g. "A1.1").
        exposed_element: What is at risk.
        exposure_indicators: Normalised exposure indicators and weights.
        vulnerability_indicators: Normalised vulnerability indicators.
        weight: This category's weight within its Macro Category.
        component_weights: (w_HV, w_EV, w_VV) for equation (7).
    """

    name: str
    exposed_element: str
    exposure_indicators: list[WeightedIndicator]
    vulnerability_indicators: list[WeightedIndicator]
    weight: float = 1.0
    component_weights: tuple[float, float, float] | None = None

    def exposure_value(self) -> float:
        """Equation (5)."""
        return aggregate_weighted(self.exposure_indicators)

    def vulnerability_value(self) -> float:
        """Equation (6)."""
        return aggregate_weighted(self.vulnerability_indicators)

    def risk_value(self, hazard_value: float) -> float:
        """Equation (7), given the Hazard Value shared across the Issue."""
        return risk_value(
            hazard_value,
            self.exposure_value(),
            self.vulnerability_value(),
            self.component_weights,
        )


@dataclass
class MacroCategory:
    """An Urban Sector (RNTool) or Building System Domain (RBTool), §4.3.1."""

    name: str
    risk_categories: list[RiskCategory]
    weight: float = 1.0

    def risk_value(self, hazard_value: float) -> float:
        """Equation (8): weighted mean of this Macro Category's Risk Values."""
        return aggregate_weighted(
            [
                WeightedIndicator(rc.name, rc.risk_value(hazard_value), rc.weight)
                for rc in self.risk_categories
            ]
        )


@dataclass
class Issue:
    """One hazard module (§4.3.2, Level 1), carrying its own Hazard Value."""

    name: str
    hazard_indicators: list[WeightedIndicator]
    macro_categories: list[MacroCategory]
    weight: float = 1.0

    def hazard_value(self) -> float:
        """Equation (4). Shared by every Risk Category under this Issue."""
        return aggregate_weighted(self.hazard_indicators)

    def risk_value(self) -> float:
        """Equation (9): weighted mean of this Issue's Macro Category values."""
        hv = self.hazard_value()
        return aggregate_weighted(
            [
                WeightedIndicator(mc.name, mc.risk_value(hv), mc.weight)
                for mc in self.macro_categories
            ]
        )


@dataclass
class Assessment:
    """A full contextualised assessment: the Issues selected for a context."""

    name: str
    issues: list[Issue] = field(default_factory=list)

    def overall_risk_value(self) -> float:
        """Equation (10).

        §4.4.3.8 is unusually blunt about how to read this number: aggregation
        lets low values compensate for high ones, so the Overall Risk Value
        can conceal a critical condition in a single hazard or component, and
        must always be reported alongside the disaggregated results. The
        cascade analysis in this repository is a worked case of exactly that
        concealment.
        """
        return aggregate_weighted(
            [
                WeightedIndicator(issue.name, issue.risk_value(), issue.weight)
                for issue in self.issues
            ]
        )

    def disaggregated(self) -> dict[str, float]:
        """Every Risk Value the assessment produces, keyed by hierarchy path."""
        out: dict[str, float] = {}
        for issue in self.issues:
            hv = issue.hazard_value()
            out[f"{issue.name}"] = issue.risk_value()
            for mc in issue.macro_categories:
                out[f"{issue.name}/{mc.name}"] = mc.risk_value(hv)
                for rc in mc.risk_categories:
                    out[f"{issue.name}/{mc.name}/{rc.name}"] = rc.risk_value(hv)
        out["OVERALL"] = self.overall_risk_value()
        return out


def cross_hazard_value(
    values_by_issue: dict[str, float], weights: dict[str, float] | None = None
) -> float:
    """Equations (11) and (12): aggregate one entity's risk across Issues.

    Used for an Exposed Element (11) or a Macro Category (12). §4.5 is where
    the method looks for entities repeatedly affected by different hazards --
    the compound-hazard reading that a per-Issue result cannot give.
    """
    names = list(values_by_issue)
    if weights is None:
        w = dict(zip(names, equal_weights(len(names))))
    else:
        w = weights
    return aggregate_weighted(
        [WeightedIndicator(n, values_by_issue[n], w[n]) for n in names]
    )


def response_effectiveness(rv_t0: float, rv_t1: float) -> float:
    """Equations (14)-(17): absolute net change in assessed risk.

    Positive means risk fell between the baseline and the reference horizon.
    §4.7.3.1 cautions that the result also absorbs changes in hazard, exposure
    and vulnerability unrelated to the response, so it is not by itself the
    risk reduction attributable to the intervention.
    """
    return float(rv_t0 - rv_t1)


def relative_response_effectiveness(rv_t0: float, rv_t1: float) -> float:
    """Equation (18): response effectiveness as a percentage of baseline risk.

    Needed when comparing interventions across Risk Categories whose baseline
    risk differs; an absolute reduction of 0.05 means something different at a
    baseline of 0.1 than at 0.9.

    Raises:
        ValueError: if baseline risk is zero, where the ratio is undefined.
    """
    if rv_t0 == 0:
        raise ValueError(
            "relative response effectiveness is undefined for a zero baseline "
            "risk (§4.7.3.2 requires the baseline to be greater than zero)"
        )
    return float((rv_t0 - rv_t1) / rv_t0 * 100.0)


def residual_risk(rv_t1: float) -> float:
    """Equations (19)-(23): the risk remaining at the reference horizon.

    Trivial arithmetically and load-bearing conceptually: §4.7.4 requires it
    to be reported separately from response effectiveness, because a large
    reduction can still leave an unacceptable level of risk.
    """
    return float(rv_t1)


def geometric_sensitivity(
    hazard: float, exposure: float, vulnerability: float
) -> dict[str, float]:
    """Partial derivatives of equation (7) under equal weights.

    Not part of the published method. Useful when reading results, because the
    geometric mean makes the Risk Value most sensitive to whichever component
    is smallest -- so the question "what would move this number" has a
    different answer for different Risk Categories, and it is not obvious from
    the Risk Value alone.
    """
    w = 1.0 / 3.0
    rv = risk_value(hazard, exposure, vulnerability)
    out = {}
    for name, value in (
        ("hazard", hazard),
        ("exposure", exposure),
        ("vulnerability", vulnerability),
    ):
        out[name] = float(w * rv / value) if value > 0 else float("inf")
    return out


def summarise(values: dict[str, float]) -> str:
    """One-line-per-entry report of a disaggregated assessment."""
    from .normalise import band

    width = max(len(k) for k in values)
    lines = [
        f"{k:<{width}}  {v:.4f}  {band(float(np.clip(v, 0, 1)))}"
        for k, v in values.items()
    ]
    return "\n".join(lines)
