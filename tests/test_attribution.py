"""Root-cause attribution.

The question Hahmann and Kedrowski (COSIT 2024) put at the centre of their
work: not how likely an asset is to fail, but *why* it did. Their example is
a hospital with no water whose root cause turns out to be electrical.

Here the propagation is probabilistic, so there is no single cause to name
and the output is a distribution over causes. Two properties make that
distribution trustworthy and both are tested below: the Shapley split is
exact rather than heuristic, and the attribution conserves — every unit of
expected service loss is traced to exactly one root.
"""

import itertools
import math

import numpy as np
import pytest

from rbe_cascade import attribution as attr
from rbe_cascade.hydrology import (
    RainfallEvent,
    direct_failure_probability,
    flood_field,
)
from rbe_cascade.network import (
    ELECTRIC,
    WATER,
    Asset,
    AssetNetwork,
    Dependency,
    propagate,
)
from rbe_cascade.synthetic import build_city


def brute_force_shapley(q):
    """Shapley by its definition, summing over every coalition.

    The reference the quadrature is checked against. Exponential, so it is
    only usable for small n -- which is the point of the quadrature.
    """
    n = len(q)
    phi = np.zeros(n)
    for k in range(n):
        others = [j for j in range(n) if j != k]
        for size in range(n):
            for subset in itertools.combinations(others, size):
                weight = (math.factorial(size) * math.factorial(n - 1 - size)
                          / math.factorial(n))
                phi[k] += weight * q[k] * np.prod([1 - q[j] for j in subset])
    return phi


def hospital_chain():
    """The paper's case: a hospital with no water, caused by electricity.

    Only the substation floods. The pump needs power, the hospital needs
    water. A correct attribution names the substation, not the pump.
    """
    assets = [
        Asset("substation", "substation", 0, 0, 2.0, 0.45, "Energy",
              provides=frozenset({ELECTRIC})),
        Asset("pump", "pump", 100, 0, 30.0, 0.30, "Water",
              requires=frozenset({ELECTRIC}), provides=frozenset({WATER})),
        Asset("hospital", "hospital", 200, 0, 35.0, 0.60, "Health",
              requires=frozenset({WATER})),
    ]
    deps = [
        Dependency("substation", "pump", 1.0, 1.0, service_type=ELECTRIC),
        Dependency("pump", "hospital", 1.0, 1.0, service_type=WATER),
    ]
    return AssetNetwork(assets=assets, dependencies=deps)


def flooded_city():
    city = build_city()
    event = RainfallEvent(name="design", depth_mm=62.0, duration_h=6.0,
                          soil_moisture=0.82)
    result = propagate(
        city, direct_failure_probability(city, flood_field(city, event))
    )
    return city, result


class TestShapleySplit:
    def test_matches_brute_force_exactly(self):
        """Quadrature, not sampling: this must agree to machine precision."""
        rng = np.random.default_rng(0)
        worst = 0.0
        for n in range(1, 9):
            for _ in range(25):
                q = rng.uniform(0, 1, n)
                worst = max(worst, float(np.max(
                    np.abs(attr.shapley_split(q) - brute_force_shapley(q))
                )))
        assert worst < 1e-12

    def test_efficiency_the_parts_sum_to_the_whole(self):
        rng = np.random.default_rng(1)
        for n in (1, 2, 3, 5, 10, 25, 60):
            q = rng.uniform(0, 1, n)
            assert attr.shapley_split(q).sum() == pytest.approx(
                1 - np.prod(1 - q), abs=1e-10
            )

    def test_a_channel_that_cannot_fail_gets_nothing(self):
        assert attr.shapley_split(np.array([0.4, 0.0]))[1] == 0.0

    def test_equal_channels_split_equally(self):
        parts = attr.shapley_split(np.array([0.5, 0.5, 0.5]))
        assert parts[0] == pytest.approx(parts[1]) == pytest.approx(parts[2])

    def test_a_certain_channel_does_not_take_everything(self):
        """A channel that always fails still shares credit.

        The naive answer gives the certain channel the whole probability.
        Shapley does not, because in the orderings where the other channel
        comes first, the other channel is what failed.
        """
        parts = attr.shapley_split(np.array([1.0, 0.5]))
        assert parts.sum() == pytest.approx(1.0)
        assert parts[1] > 0.0
        assert parts[0] == pytest.approx(0.75)

    def test_order_does_not_matter(self):
        """What the sequential split gets wrong and this does not."""
        q = np.array([0.2, 0.7, 0.45])
        a = attr.shapley_split(q)
        b = attr.shapley_split(q[::-1])[::-1]
        assert np.allclose(a, b)

    def test_rejects_values_outside_the_unit_interval(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            attr.shapley_split(np.array([0.5, 1.4]))

    def test_empty_and_single(self):
        assert attr.shapley_split(np.array([])).size == 0
        assert attr.shapley_split(np.array([0.3]))[0] == 0.3


class TestAttribution:
    def test_the_parts_sum_to_each_asset_s_service_loss(self):
        city, result = flooded_city()
        assert attr.attribute(city, result).check() < 1e-12

    def test_an_isolated_asset_is_its_own_cause(self):
        net = AssetNetwork(
            [Asset("a", "streetlight", 0, 0, 1.0, 0.5, "Transport")], []
        )
        result = propagate(net, np.array([0.4]))
        att = attr.attribute(net, result)
        assert att.direct[0] == pytest.approx(0.4)
        assert att.via == {}


class TestRootCause:
    def test_the_hospital_s_water_problem_is_electrical(self):
        """The paper's headline query, answered on this model.

        Only the substation is flooded. The hospital has lost water. The
        explanation must name the substation -- the pump is a conduit, not a
        cause.
        """
        net = hospital_chain()
        direct = np.array([0.9, 0.0, 0.0])  # only the substation floods
        result = propagate(net, direct)

        explanation = attr.explain(net, result, "hospital")
        assert explanation.service_loss == pytest.approx(0.9)
        assert explanation.direct_share == pytest.approx(0.0)

        roots = [c.asset_id for c in explanation.causes if c.is_root]
        assert roots == ["substation"]
        assert explanation.causes[0].share == pytest.approx(1.0)

    def test_the_explanation_names_the_path_it_came_through(self):
        net = hospital_chain()
        result = propagate(net, np.array([0.9, 0.0, 0.0]))
        text = attr.explain(net, result, "hospital").text()
        assert "substation" in text
        assert "pump" in text  # the conduit is shown, as "via"

    def test_the_conduit_is_not_credited_as_a_root(self):
        net = hospital_chain()
        result = propagate(net, np.array([0.9, 0.0, 0.0]))
        causes = attr.explain(net, result, "hospital").causes
        assert all(c.asset_id != "pump" for c in causes if c.is_root)

    def test_two_independent_causes_are_split_not_picked(self):
        """A CCTV camera needs power and data, and can lose either.

        A binary reachability model has to choose one. This reports both
        with their shares, which is the honest answer when both are real.
        """
        city, result = flooded_city()
        att = attr.attribute(city, result)
        cams = [i for i, a in enumerate(city.assets) if a.kind == "cctv"]
        worst = max(cams, key=lambda i: result.service_loss[i]
                    - result.direct_loss[i])
        causes = attr.explain(city, result, city.ids()[worst], att).causes
        roots = [c for c in causes if c.is_root]
        assert len(roots) >= 2
        assert sum(c.share for c in roots) == pytest.approx(1.0, abs=0.01)
        assert {c.kind for c in roots} == {"feeder_cabinet", "comms_node"}

    def test_a_dry_asset_has_no_explanation_to_give(self):
        net = hospital_chain()
        result = propagate(net, np.array([0.0, 0.0, 0.0]))
        explanation = attr.explain(net, result, "hospital")
        assert explanation.service_loss == 0.0
        assert "no service loss" in explanation.text()

    def test_a_cycle_does_not_hang_the_trace(self):
        """Ring mains and mutual backup are real; the walk must terminate."""
        assets = [
            Asset(f"n{i}", "feeder_cabinet", i * 10.0, 0.0, 5.0, 0.3, "Energy")
            for i in range(3)
        ]
        deps = [
            Dependency("n0", "n1", 0.9, 1.0), Dependency("n1", "n2", 0.9, 1.0),
            Dependency("n2", "n0", 0.9, 1.0),
        ]
        net = AssetNetwork(assets, deps)
        result = propagate(net, np.array([0.5, 0.0, 0.0]))
        explanation = attr.explain(net, result, "n2")
        assert explanation.causes
        assert explanation.causes[0].asset_id == "n0"


class TestInfluence:
    def test_influence_conserves_total_service_loss(self):
        """Every unit of expected loss is traced to exactly one root.

        The strongest available check: if this drifts, some failure is being
        either double-counted or lost, and the ranking is not a ranking of
        anything.
        """
        city, result = flooded_city()
        influence = attr.root_cause_influence(city, result)
        assert influence.sum() == pytest.approx(
            float(result.service_loss.sum()), abs=1e-9
        )

    def test_a_root_is_credited_with_what_it_takes_down(self):
        net = hospital_chain()
        result = propagate(net, np.array([0.9, 0.0, 0.0]))
        influence = attr.root_cause_influence(net, result)
        # Substation, pump and hospital all out with probability 0.9.
        assert influence[0] == pytest.approx(2.7)
        assert influence[1] == pytest.approx(0.0)
        assert influence[2] == pytest.approx(0.0)

    def test_an_asset_that_feeds_nothing_causes_only_itself(self):
        city, result = flooded_city()
        att = attr.attribute(city, result)
        influence = attr.root_cause_influence(city, result, att)
        lamps = [i for i, a in enumerate(city.assets)
                 if a.kind == "streetlight" and result.direct_loss[i] > 0.5]
        assert lamps
        for i in lamps:
            assert influence[i] == pytest.approx(att.direct[i])

    def test_the_table_ranks_cabinets_above_the_lamps_they_feed(self):
        city, result = flooded_city()
        rows = attr.influence_table(city, result, top=5)
        assert rows[0]["kind"] in ("feeder_cabinet", "substation", "comms_node")
        assert rows[0]["caused_elsewhere"] > 0
        assert rows == sorted(rows, key=lambda r: -r["assets_lost"])

    def test_influence_differs_from_criticality_where_there_is_redundancy(self):
        """Attribution explains; criticality decides. They disagree, by a lot.

        Two substations, each 0.9 likely to flood, both feeding one cabinet,
        which therefore fails with probability 1 - 0.1*0.1 = 0.99.

        Attribution gives each substation half of that 0.99, because by
        symmetry each is equally responsible for it. Hardening one recovers
        far less -- the cabinet still has the other substation failing it, so
        its loss only falls from 0.99 to 0.90. Blame 0.495, benefit 0.09: a
        factor of five and a half.

        Reporting attribution as though it were a hardening benefit would
        promise a city five times the risk reduction the money buys. That is
        why these are two functions and not one.
        """
        from rbe_cascade.network import counterfactual_criticality

        assets = [
            Asset("subA", "substation", 0, 0, 2.0, 0.45, "Energy"),
            Asset("subB", "substation", 50, 0, 2.0, 0.45, "Energy"),
            Asset("cab", "feeder_cabinet", 25, 0, 9.0, 0.25, "Energy"),
        ]
        deps = [Dependency("subA", "cab", 1.0, 1.0),
                Dependency("subB", "cab", 1.0, 1.0)]
        net = AssetNetwork(assets, deps)
        direct = np.array([0.9, 0.9, 0.0])
        result = propagate(net, direct)
        assert result.service_loss[2] == pytest.approx(0.99)

        att = attr.attribute(net, result)
        influence = attr.root_cause_influence(net, result, att)

        # Blame for the cabinet, split evenly by symmetry.
        blame_for_cabinet = att.via[(2, 0)]
        assert blame_for_cabinet == pytest.approx(0.495)
        assert att.via[(2, 1)] == pytest.approx(0.495)

        # Benefit of hardening subA: the cabinet goes 0.99 -> 0.90, so 0.09.
        criticality = counterfactual_criticality(net, direct)
        crit_a = (criticality["subA"] if isinstance(criticality, dict)
                  else criticality[0])
        benefit_for_cabinet = crit_a - direct[0]
        assert benefit_for_cabinet == pytest.approx(0.09, abs=1e-9)

        # The two answers differ by more than five times.
        assert blame_for_cabinet / benefit_for_cabinet > 5.0
        assert influence[0] == pytest.approx(0.9 + 0.495)
