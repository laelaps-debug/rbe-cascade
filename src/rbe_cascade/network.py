"""Asset dependency networks and cascade propagation.

This is the part of the repository that is not in CWA 18284:2026.

The published method assesses each Risk Category independently and then
aggregates by weighted mean (§4.4.3.6-4.4.3.8). Nothing in that chain lets
one exposed element's Risk Value depend on another's. A street light that
fails because the feeder cabinet supplying it was submerged is, in the method
as written, a separate Risk Category that happens to score badly -- the
dependency is invisible, and so is the fact that hardening the cabinet would
fix both.

What follows computes a service-loss probability over a dependency graph and
returns it on [0, 1]. That range is deliberate: §4.4.2 requires every
indicator to be normalised to [0, 1] and §4.4.3.4 aggregates them by weighted
sum, so a probability of service loss is a legal vulnerability indicator and
drops into equation (6) without modifying the method. An extension that needs
the method changed to accommodate it is an extension nobody adopts.

The propagation is

    P(i) = 1 - (1 - d(i)) * prod_{j in up(i)} (1 - P(j) * c(j,i) * k(j,i))

where d(i) is the probability that asset i fails from direct physical cause,
c(j,i) the strength of i's dependence on j, and k(j,i) the confidence that the
dependency exists at all. Reading it: i survives only if it survives direct
damage AND is not taken down through any of its dependencies, with each
dependency path discounted by both its strength and how sure we are it is
real.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_ITERATIONS = 500
CONVERGENCE_TOL = 1e-12


#: Service types an asset can provide or require. Named rather than free
#: strings so that a typo in a dependency becomes an error at construction
#: instead of an edge that silently never fires.
ELECTRIC = "electric"
WATER = "water"
SEWER = "sewer"
COMMUNICATION = "communication"
TRANSPORT_SERVICE = "transport"
MEDICAL = "medical"

SERVICE_TYPES: frozenset[str] = frozenset(
    {ELECTRIC, WATER, SEWER, COMMUNICATION, TRANSPORT_SERVICE, MEDICAL}
)


@dataclass(frozen=True)
class Asset:
    """One physical asset in the network.

    Attributes:
        id: Unique identifier.
        kind: Asset class, e.g. "streetlight", "feeder_cabinet", "cctv".
        x, y: Position in metres on a local grid.
        elevation: Ground level in metres, used by the hydrology layer.
        threshold_m: Water depth at which this asset fails outright.
        sector: The Macro Category (Urban Sector) it belongs to.
        requires: Service types this asset actually needs to function. An
            empty set means "unspecified", which is permissive -- see
            `AssetNetwork.filter_by_service_type`.
        provides: Service types this asset supplies to others. Informational;
            the dependency edge carries the authoritative type.
        receptor: True for something people use rather than infrastructure
            that serves other infrastructure -- a school, a care home, a
            clinic. The distinction is not cosmetic: a count of failed
            assets and a count of failed places people go are different
            quantities, and reporting one as the other is how a model
            flatters itself.
        people: How many people this receptor serves, where that is known.
            `None` means unknown and is NOT zero. Defaulting an unknown
            population to zero makes it vanish from every total while the
            total still looks precise, so the reporting counts coverage
            separately and says how much of it is missing.
    """

    id: str
    kind: str
    x: float
    y: float
    elevation: float
    threshold_m: float
    sector: str
    requires: frozenset[str] = frozenset()
    provides: frozenset[str] = frozenset()
    receptor: bool = False
    people: float | None = None

    def __post_init__(self) -> None:
        if self.people is not None and self.people < 0:
            raise ValueError(
                f"asset {self.id!r} has negative population {self.people}"
            )
        if self.people is not None and not self.receptor:
            raise ValueError(
                f"asset {self.id!r} carries a population but is not marked a "
                f"receptor; population belongs to places people use"
            )
        for name, value in (("requires", self.requires),
                            ("provides", self.provides)):
            unknown = set(value) - SERVICE_TYPES
            if unknown:
                raise ValueError(
                    f"asset {self.id!r} {name} unknown service type(s) "
                    f"{sorted(unknown)}; known: {sorted(SERVICE_TYPES)}"
                )


@dataclass(frozen=True)
class Dependency:
    """A directed service dependency: `downstream` needs `upstream`.

    Attributes:
        upstream: Id of the asset depended upon.
        downstream: Id of the asset that loses service.
        strength: Probability that losing upstream takes downstream out,
            given the dependency exists. 1.0 is a hard power or data feed.
        confidence: Probability that this dependency exists as recorded.
            Below 1 where topology was inferred rather than surveyed -- which
            is the normal case in municipal asset registers.
        service_type: What is carried along this edge -- power, water, data.
            None means unspecified, which is permissive.
    """

    upstream: str
    downstream: str
    strength: float = 1.0
    confidence: float = 1.0
    service_type: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("strength", self.strength),
            ("confidence", self.confidence),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must lie in [0, 1], got {value} for "
                    f"{self.upstream} -> {self.downstream}"
                )
        if self.upstream == self.downstream:
            raise ValueError(f"asset {self.upstream} cannot depend on itself")
        if self.service_type is not None and self.service_type not in SERVICE_TYPES:
            raise ValueError(
                f"unknown service type {self.service_type!r} on "
                f"{self.upstream} -> {self.downstream}; "
                f"known: {sorted(SERVICE_TYPES)}"
            )


@dataclass
class AssetNetwork:
    """A set of assets and the dependencies between them."""

    assets: list[Asset]
    dependencies: list[Dependency] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._index = {a.id: i for i, a in enumerate(self.assets)}
        if len(self._index) != len(self.assets):
            raise ValueError("asset ids must be unique")
        for dep in self.dependencies:
            for end in (dep.upstream, dep.downstream):
                if end not in self._index:
                    raise ValueError(f"dependency references unknown asset {end!r}")

    @property
    def n(self) -> int:
        return len(self.assets)

    def index(self, asset_id: str) -> int:
        return self._index[asset_id]

    def ids(self) -> list[str]:
        return [a.id for a in self.assets]

    def upstream_of(self, asset_id: str) -> list[Dependency]:
        return [d for d in self.dependencies if d.downstream == asset_id]

    def filter_by_service_type(self) -> tuple[AssetNetwork, list[Dependency]]:
        """Drop edges whose downstream asset does not require that service.

        Reachability is not dependence. An asset that serves a whole area
        serves everything in it, but not everything in it needs what it
        supplies: a water outage does not darken a substation. Propagating
        over raw reachability therefore overstates the cascade, and the error
        compounds with every hop. Hahmann and Kedrowski (COSIT 2024) name
        this and fix it by intersecting reachability with a stated
        requirement -- their `assetCriticallyServes` is `assetServes` AND
        `assetOfTypeRequiredBy`. This is that intersection.

        It is a no-op on a single-utility graph, where every edge is
        trivially type-correct, which is why it can be added now without
        changing any published result. It stops being a no-op the moment a
        second utility enters the graph, and at that point it is the
        difference between a cascade and an overestimate.

        Permissive by design: an edge with no `service_type`, or a downstream
        asset with an empty `requires`, is kept. An unannotated graph
        therefore behaves exactly as before rather than silently emptying
        itself -- absent information is not evidence of independence.

        Returns:
            The filtered network, and the dependencies that were dropped so
            the caller can report them rather than discard them silently.
        """
        kept: list[Dependency] = []
        dropped: list[Dependency] = []
        for dep in self.dependencies:
            downstream = self.assets[self._index[dep.downstream]]
            unspecified = dep.service_type is None or not downstream.requires
            if unspecified or dep.service_type in downstream.requires:
                kept.append(dep)
            else:
                dropped.append(dep)
        return AssetNetwork(assets=self.assets, dependencies=kept), dropped

    def service_type_coverage(self) -> dict[str, float]:
        """How much of the graph carries the annotation the filter needs.

        An unannotated graph passes the filter untouched, so coverage is the
        only way to tell "checked and correct" from "not checked at all".
        Anything reporting a filtered cascade should report this beside it.
        """
        if not self.dependencies:
            return {"edges_typed": 0.0, "assets_with_requires": 0.0}
        typed = sum(d.service_type is not None for d in self.dependencies)
        stated = sum(bool(a.requires) for a in self.assets)
        return {
            "edges_typed": typed / len(self.dependencies),
            "assets_with_requires": stated / self.n if self.n else 0.0,
        }

    def by_sector(self) -> dict[str, list[Asset]]:
        out: dict[str, list[Asset]] = {}
        for a in self.assets:
            out.setdefault(a.sector, []).append(a)
        return out

    def has_cycle(self) -> bool:
        """Whether the dependency graph contains a directed cycle.

        Real networks do: ring mains, mutual backup, cross-fed signals. The
        propagation below handles them, so this is reported rather than
        rejected -- but an exact topological-order solution only exists
        without them, which matters for testing.
        """
        try:
            self.topological_order()
            return False
        except ValueError:
            return True

    def topological_order(self) -> list[str]:
        """Asset ids in dependency order, upstream first (Kahn's algorithm).

        Raises:
            ValueError: if the graph has a cycle.
        """
        indegree = {a.id: 0 for a in self.assets}
        adjacency: dict[str, list[str]] = {a.id: [] for a in self.assets}
        for dep in self.dependencies:
            adjacency[dep.upstream].append(dep.downstream)
            indegree[dep.downstream] += 1

        queue = [i for i, d in indegree.items() if d == 0]
        order: list[str] = []
        while queue:
            node = queue.pop()
            order.append(node)
            for nxt in adjacency[node]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(order) != self.n:
            raise ValueError("graph has a cycle; no topological order exists")
        return order


@dataclass
class PropagationResult:
    """Outcome of a cascade propagation."""

    service_loss: np.ndarray
    direct_loss: np.ndarray
    iterations: int
    converged: bool
    ids: list[str]

    def as_dict(self) -> dict[str, float]:
        return dict(zip(self.ids, (float(v) for v in self.service_loss)))

    @property
    def cascade_contribution(self) -> np.ndarray:
        """Service loss attributable to dependencies rather than direct damage.

        The gap between these two arrays is the entire argument for the
        extension: where it is zero the published method already has the right
        answer, and where it is large the method is understating.
        """
        return self.service_loss - self.direct_loss


def propagate(
    network: AssetNetwork,
    direct_loss: np.ndarray | dict[str, float],
    max_iterations: int = MAX_ITERATIONS,
    tol: float = CONVERGENCE_TOL,
) -> PropagationResult:
    """Fixed-point service-loss propagation over the dependency graph.

    Iterates the propagation equation to convergence. The update is monotone
    non-decreasing in every component and bounded above by 1, so the sequence
    converges; on an acyclic graph it reaches the exact answer within as many
    iterations as the longest dependency chain, and `test_cascade.py` checks
    the iterative result against an exact topological-order computation.

    Using one iterative solver for both cases, rather than branching on
    acyclicity, means cyclic topologies -- ring mains, mutual backup -- are
    handled by the same tested code path instead of a special case.

    Args:
        network: The asset network.
        direct_loss: Probability of failure from direct physical cause, per
            asset: an array in `network.ids()` order, or a mapping.
        max_iterations: Give up after this many sweeps.
        tol: Convergence threshold on the largest per-asset change.

    Returns:
        A `PropagationResult`. Check `.converged` before using the values.
    """
    d = _as_array(network, direct_loss)
    if np.any((d < 0) | (d > 1)):
        raise ValueError("direct loss probabilities must lie in [0, 1]")

    idx = network.index
    # Precompute upstream edges per downstream node as index triples.
    incoming: list[list[tuple[int, float]]] = [[] for _ in range(network.n)]
    for dep in network.dependencies:
        incoming[idx(dep.downstream)].append(
            (idx(dep.upstream), dep.strength * dep.confidence)
        )

    p = d.copy()
    converged = False
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        survival = 1.0 - d
        for i, ups in enumerate(incoming):
            for j, w in ups:
                survival[i] *= 1.0 - p[j] * w
        new_p = 1.0 - survival
        delta = float(np.max(np.abs(new_p - p)))
        p = new_p
        if delta <= tol:
            converged = True
            break

    return PropagationResult(
        service_loss=p,
        direct_loss=d,
        iterations=iterations,
        converged=converged,
        ids=network.ids(),
    )


def propagate_exact_dag(
    network: AssetNetwork, direct_loss: np.ndarray | dict[str, float]
) -> np.ndarray:
    """Exact propagation by a single pass in topological order.

    Only valid on an acyclic graph, where every upstream value is final before
    it is used. Exists to give `propagate` something independent to be tested
    against rather than to be called in anger.

    Raises:
        ValueError: if the graph has a cycle.
    """
    d = _as_array(network, direct_loss)
    order = network.topological_order()
    idx = network.index
    p = d.copy()
    incoming: dict[str, list[Dependency]] = {a.id: [] for a in network.assets}
    for dep in network.dependencies:
        incoming[dep.downstream].append(dep)
    for node in order:
        i = idx(node)
        survival = 1.0 - d[i]
        for dep in incoming[node]:
            survival *= 1.0 - p[idx(dep.upstream)] * dep.strength * dep.confidence
        p[i] = 1.0 - survival
    return p


def propagate_with_confidence_bands(
    network: AssetNetwork,
    direct_loss: np.ndarray | dict[str, float],
    n_samples: int = 500,
    percentiles: tuple[float, ...] = (5.0, 50.0, 95.0),
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Monte Carlo over which inferred dependencies are real.

    The deterministic propagation folds confidence in as a multiplier, which
    gives a point estimate but hides how much of the result rests on topology
    nobody surveyed. Here each dependency is instead present or absent with
    probability `confidence`, and the propagation runs over sampled graphs.

    This is the answer to the obvious question about an inferred network --
    what happens to the result when the topology is mostly guesswork -- and
    the honest answer is visible in the width of the band rather than argued
    for in prose.

    Returns:
        Mapping from "p5"/"p50"/"p95" (per the requested percentiles) to
        per-asset arrays, plus "mean".
    """
    if n_samples == 0:
        zeros = np.zeros(network.n)
        return {f"p{int(q)}": zeros for q in percentiles} | {"mean": zeros}

    rng = np.random.default_rng(seed)
    d = _as_array(network, direct_loss)
    samples = np.empty((n_samples, network.n))

    for s in range(n_samples):
        present = [
            Dependency(dep.upstream, dep.downstream, dep.strength, 1.0)
            for dep in network.dependencies
            if rng.random() < dep.confidence
        ]
        sampled = AssetNetwork(assets=network.assets, dependencies=present)
        samples[s] = propagate(sampled, d).service_loss

    out = {
        f"p{int(q)}": np.percentile(samples, q, axis=0) for q in percentiles
    }
    out["mean"] = samples.mean(axis=0)
    return out


def counterfactual_criticality(
    network: AssetNetwork,
    direct_loss: np.ndarray | dict[str, float],
    candidates: list[str] | None = None,
) -> dict[str, float]:
    """Total service loss removed by hardening each asset, one at a time.

    For each candidate, the propagation is re-run with that asset's direct
    failure probability set to zero, and the drop in summed service loss
    across the network is recorded. This answers which single intervention
    removes the most cascade, which is a different question from which asset
    is most likely to fail -- and the two give different answers whenever the
    network is at all concentrated.

    Expensive: one full propagation per candidate. Pass `candidates` to score
    a shortlist rather than every asset.
    """
    d = _as_array(network, direct_loss)
    baseline = float(propagate(network, d).service_loss.sum())
    targets = candidates if candidates is not None else network.ids()

    out: dict[str, float] = {}
    for asset_id in targets:
        hardened = d.copy()
        hardened[network.index(asset_id)] = 0.0
        out[asset_id] = baseline - float(
            propagate(network, hardened).service_loss.sum()
        )
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))


def greedy_hardening_set(
    network: AssetNetwork,
    direct_loss: np.ndarray | dict[str, float],
    budget: int,
    candidates: list[str] | None = None,
) -> list[str]:
    """Choose `budget` assets to harden, re-scoring after every pick.

    Ranking assets by their individual counterfactual effect and taking the
    top k is the obvious approach and the wrong one. The effects overlap: two
    cabinets on the same substation each look valuable in isolation, and
    protecting both is worth much less than twice protecting one, because the
    substation above them is still the single point of failure. Ranked
    independently they both make the list anyway.

    Total service loss removed is monotone and has diminishing returns in the
    set of hardened assets, so greedy selection -- take the best remaining
    pick, apply it, re-score everything against the new state, repeat -- is
    the standard answer and carries the usual (1 - 1/e) guarantee for
    submodular maximisation.

    Costs budget x |candidates| propagations, so pass a shortlist on anything
    large. Restricting candidates to assets with non-zero direct loss is
    usually safe: hardening an asset that cannot fail changes nothing.
    """
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget}")
    d = _as_array(network, direct_loss)
    pool = list(candidates) if candidates is not None else [
        a for a, v in zip(network.ids(), d) if v > 0.0
    ]

    chosen: list[str] = []
    current = d.copy()
    for _ in range(min(budget, len(pool))):
        baseline = float(propagate(network, current).service_loss.sum())
        best_id, best_gain = None, -np.inf
        for asset_id in pool:
            if asset_id in chosen:
                continue
            trial = current.copy()
            trial[network.index(asset_id)] = 0.0
            gain = baseline - float(propagate(network, trial).service_loss.sum())
            if gain > best_gain:
                best_id, best_gain = asset_id, gain
        if best_id is None or best_gain <= 0:
            break
        chosen.append(best_id)
        current[network.index(best_id)] = 0.0
    return chosen


def _as_array(
    network: AssetNetwork, values: np.ndarray | dict[str, float]
) -> np.ndarray:
    if isinstance(values, dict):
        missing = set(network.ids()) - set(values)
        if missing:
            raise ValueError(f"no value supplied for {sorted(missing)[:5]}")
        return np.array([float(values[i]) for i in network.ids()])
    arr = np.asarray(values, dtype=float)
    if arr.shape != (network.n,):
        raise ValueError(
            f"expected one value per asset ({network.n}), got shape {arr.shape}"
        )
    return arr.copy()
