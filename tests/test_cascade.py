"""Tests for the cascade propagation.

The important one is `test_iterative_matches_exact_on_dags`: the solver used
everywhere is iterative, and it is checked against an independent exact
computation by topological order on graphs where that exact answer exists.
"""

import numpy as np
import pytest

from rbe_cascade.network import (
    Asset,
    AssetNetwork,
    Dependency,
    counterfactual_criticality,
    greedy_hardening_set,
    propagate,
    propagate_exact_dag,
    propagate_with_confidence_bands,
)


def asset(aid, sector="Energy", elevation=5.0, threshold=0.3):
    return Asset(id=aid, kind="generic", x=0.0, y=0.0, elevation=elevation,
                 threshold_m=threshold, sector=sector)


def chain(n):
    """a0 -> a1 -> ... -> a(n-1), every dependency hard and certain."""
    assets = [asset(f"a{i}") for i in range(n)]
    deps = [Dependency(f"a{i}", f"a{i+1}", 1.0, 1.0) for i in range(n - 1)]
    return AssetNetwork(assets=assets, dependencies=deps)


class TestValidation:
    def test_duplicate_ids_rejected(self):
        with pytest.raises(ValueError, match="unique"):
            AssetNetwork(assets=[asset("a"), asset("a")])

    def test_dependency_on_unknown_asset_rejected(self):
        with pytest.raises(ValueError, match="unknown asset"):
            AssetNetwork(assets=[asset("a")],
                         dependencies=[Dependency("a", "ghost")])

    def test_self_dependency_rejected(self):
        with pytest.raises(ValueError, match="cannot depend on itself"):
            Dependency("a", "a")

    def test_strength_out_of_range_rejected(self):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            Dependency("a", "b", strength=1.5)

    def test_direct_loss_out_of_range_rejected(self):
        net = chain(2)
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            propagate(net, np.array([0.5, 1.5]))

    def test_wrong_length_direct_loss_rejected(self):
        with pytest.raises(ValueError, match="one value per asset"):
            propagate(chain(3), np.array([0.5, 0.5]))

    def test_missing_key_in_dict_rejected(self):
        with pytest.raises(ValueError, match="no value supplied"):
            propagate(chain(3), {"a0": 0.5})


class TestPropagation:
    def test_no_dependencies_leaves_direct_loss_untouched(self):
        net = AssetNetwork(assets=[asset("a"), asset("b")])
        out = propagate(net, np.array([0.3, 0.7]))
        assert np.allclose(out.service_loss, [0.3, 0.7])
        assert np.allclose(out.cascade_contribution, 0.0)

    def test_hard_dependency_transmits_failure_completely(self):
        net = chain(2)
        out = propagate(net, np.array([1.0, 0.0]))
        assert out.service_loss[1] == pytest.approx(1.0)

    def test_two_independent_causes_combine_as_probabilities(self):
        # Downstream fails directly with 0.5, or through upstream with 0.5.
        # 1 - (1 - 0.5)(1 - 0.5) = 0.75, not 1.0.
        net = chain(2)
        out = propagate(net, np.array([0.5, 0.5]))
        assert out.service_loss[1] == pytest.approx(0.75)

    def test_strength_discounts_transmission(self):
        assets = [asset("up"), asset("down")]
        net = AssetNetwork(assets, [Dependency("up", "down", strength=0.4)])
        out = propagate(net, np.array([1.0, 0.0]))
        assert out.service_loss[1] == pytest.approx(0.4)

    def test_confidence_discounts_transmission(self):
        assets = [asset("up"), asset("down")]
        net = AssetNetwork(assets,
                           [Dependency("up", "down", strength=1.0, confidence=0.25)])
        out = propagate(net, np.array([1.0, 0.0]))
        assert out.service_loss[1] == pytest.approx(0.25)

    def test_two_upstreams_both_contribute(self):
        assets = [asset("p"), asset("q"), asset("r")]
        net = AssetNetwork(assets, [Dependency("p", "r"), Dependency("q", "r")])
        out = propagate(net, np.array([0.5, 0.5, 0.0]))
        assert out.service_loss[2] == pytest.approx(0.75)

    def test_propagation_never_decreases_loss(self):
        net = chain(5)
        d = np.array([0.2, 0.1, 0.1, 0.1, 0.1])
        out = propagate(net, d)
        assert np.all(out.service_loss >= d - 1e-12)

    def test_long_chain_converges(self):
        net = chain(40)
        d = np.zeros(40)
        d[0] = 1.0
        out = propagate(net, d)
        assert out.converged
        assert np.allclose(out.service_loss, 1.0)

    def test_as_dict_keys_match_asset_ids(self):
        net = chain(3)
        out = propagate(net, np.array([0.1, 0.2, 0.3]))
        assert list(out.as_dict()) == net.ids()


class TestAgainstExactSolution:
    @pytest.mark.parametrize("seed", range(12))
    def test_iterative_matches_exact_on_dags(self, seed):
        """The iterative solver against an independent topological-order pass.

        Random layered DAGs with varied strengths and confidences. If the
        fixed-point iteration were wrong -- wrong update order, premature
        convergence, a missed edge -- this is what would catch it.
        """
        rng = np.random.default_rng(seed)
        n_layers, per_layer = 4, 5
        assets, deps = [], []
        for layer in range(n_layers):
            for k in range(per_layer):
                assets.append(asset(f"L{layer}_{k}"))
            if layer:
                for k in range(per_layer):
                    for _ in range(rng.integers(1, 3)):
                        up = f"L{layer - 1}_{rng.integers(per_layer)}"
                        deps.append(
                            Dependency(up, f"L{layer}_{k}",
                                       strength=float(rng.uniform(0.3, 1.0)),
                                       confidence=float(rng.uniform(0.4, 1.0)))
                        )
        net = AssetNetwork(assets=assets, dependencies=deps)
        assert not net.has_cycle()

        d = rng.uniform(0.0, 0.6, net.n)
        assert np.allclose(propagate(net, d).service_loss,
                           propagate_exact_dag(net, d), atol=1e-9)

    def test_exact_solver_refuses_a_cycle(self):
        assets = [asset("a"), asset("b")]
        net = AssetNetwork(assets, [Dependency("a", "b"), Dependency("b", "a")])
        assert net.has_cycle()
        with pytest.raises(ValueError, match="cycle"):
            propagate_exact_dag(net, np.array([0.5, 0.0]))


class TestCycles:
    def test_iterative_solver_handles_a_ring(self):
        # Ring mains and mutual backup are normal in real networks, so the
        # solver has to cope rather than refuse.
        assets = [asset("a"), asset("b"), asset("c")]
        net = AssetNetwork(
            assets,
            [Dependency("a", "b"), Dependency("b", "c"), Dependency("c", "a")],
        )
        assert net.has_cycle()
        out = propagate(net, np.array([0.5, 0.0, 0.0]))
        assert out.converged
        assert np.all(out.service_loss <= 1.0)
        assert out.service_loss[1] >= 0.5

    def test_cycle_with_no_direct_loss_stays_at_zero(self):
        # Nothing fails, so nothing should propagate; a sloppy fixed point
        # could drift upward here.
        assets = [asset("a"), asset("b")]
        net = AssetNetwork(assets, [Dependency("a", "b"), Dependency("b", "a")])
        out = propagate(net, np.zeros(2))
        assert np.allclose(out.service_loss, 0.0)


class TestConfidenceBands:
    def test_band_brackets_the_point_estimate(self):
        net = AssetNetwork(
            assets=[asset(f"a{i}") for i in range(4)],
            dependencies=[
                Dependency(f"a{i}", f"a{i+1}", 1.0, 0.5) for i in range(3)
            ],
        )
        d = np.array([0.8, 0.0, 0.0, 0.0])
        bands = propagate_with_confidence_bands(net, d, n_samples=400, seed=1)
        assert np.all(bands["p5"] <= bands["p50"] + 1e-9)
        assert np.all(bands["p50"] <= bands["p95"] + 1e-9)

    def test_certain_topology_gives_a_zero_width_band(self):
        net = chain(3)  # confidence defaults to 1.0
        d = np.array([0.6, 0.0, 0.0])
        bands = propagate_with_confidence_bands(net, d, n_samples=100, seed=2)
        assert np.allclose(bands["p5"], bands["p95"], atol=1e-12)

    def test_uncertain_topology_widens_the_band(self):
        certain = chain(3)
        uncertain = AssetNetwork(
            assets=[asset(f"a{i}") for i in range(3)],
            dependencies=[Dependency(f"a{i}", f"a{i+1}", 1.0, 0.5) for i in range(2)],
        )
        d = np.array([1.0, 0.0, 0.0])
        w_certain = propagate_with_confidence_bands(certain, d, 300, seed=3)
        w_uncertain = propagate_with_confidence_bands(uncertain, d, 300, seed=3)
        spread_certain = (w_certain["p95"] - w_certain["p5"])[-1]
        spread_uncertain = (w_uncertain["p95"] - w_uncertain["p5"])[-1]
        assert spread_uncertain > spread_certain


class TestCriticality:
    def test_the_root_of_a_chain_is_the_most_critical(self):
        net = chain(5)
        d = np.full(5, 0.2)
        ranking = counterfactual_criticality(net, d)
        assert next(iter(ranking)) == "a0"

    def test_a_leaf_removes_only_itself(self):
        net = chain(3)
        d = np.array([0.0, 0.0, 0.4])
        ranking = counterfactual_criticality(net, d)
        assert ranking["a2"] == pytest.approx(0.4)

    def test_ranking_is_sorted_descending(self):
        net = chain(6)
        values = list(counterfactual_criticality(net, np.full(6, 0.3)).values())
        assert values == sorted(values, reverse=True)


class TestGreedySelection:
    def test_greedy_beats_or_matches_independent_ranking(self):
        """Why greedy exists.

        Two substations, each feeding its own subtree. Independent ranking
        can spend the whole budget inside one subtree; greedy re-scores after
        each pick and spreads across both.
        """
        assets = [asset("sub0"), asset("sub1")]
        deps = []
        for s in (0, 1):
            for k in range(6):
                assets.append(asset(f"leaf{s}_{k}"))
                deps.append(Dependency(f"sub{s}", f"leaf{s}_{k}", 1.0, 1.0))
        net = AssetNetwork(assets=assets, dependencies=deps)

        d = np.zeros(net.n)
        d[net.index("sub0")] = 0.9
        d[net.index("sub1")] = 0.85
        for s in (0, 1):
            for k in range(6):
                d[net.index(f"leaf{s}_{k}")] = 0.3

        budget = 2
        ranked = list(counterfactual_criticality(net, d))[:budget]
        greedy = greedy_hardening_set(net, d, budget)

        def remaining(targets):
            h = d.copy()
            for t in targets:
                h[net.index(t)] = 0.0
            return float(propagate(net, h).service_loss.sum())

        assert remaining(greedy) <= remaining(ranked) + 1e-9

    def test_budget_of_zero_selects_nothing(self):
        assert greedy_hardening_set(chain(4), np.full(4, 0.3), 0) == []

    def test_never_selects_an_asset_that_cannot_fail(self):
        net = chain(4)
        d = np.array([0.0, 0.0, 0.5, 0.0])
        assert greedy_hardening_set(net, d, 3) == ["a2"]

    def test_negative_budget_rejected(self):
        with pytest.raises(ValueError, match="non-negative"):
            greedy_hardening_set(chain(2), np.zeros(2), -1)
