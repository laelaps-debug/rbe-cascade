"""Why an asset is out, and which flooded asset is to blame.

`propagate` answers *how likely* each asset is to lose service.
`counterfactual_criticality` answers *what to harden*. Neither answers the
question a city engineer asks first, and the question Hahmann and Kedrowski
(COSIT 2024) put at the centre of their work: **why is this one out?** Their
example is a hospital with no water whose root cause turns out to be
electrical, because a pump lost power.

Their model is binary and their propagation is reachability, so a root cause
is simply the flooded asset at the head of the chain. Here it cannot be, and
the difference is the whole design problem. Propagation is probabilistic:

    P(i) = 1 - (1 - d(i)) * prod_j (1 - P(j) * c(j,i) * k(j,i))

so every upstream path contributes something to every downstream asset and
there is no single cause to name. What exists instead is a *distribution*
over causes, and the honest output is that distribution rather than an
arbitrary pick from it.

## Splitting one asset's failure among its causes

Asset i fails through one of several independent channels: its own flooding,
with probability q_0 = d(i), or via each upstream j, with probability
q_j = P(j)*c(j,i)*k(j,i). It survives only if every channel spares it, so
the channels compose as a noisy-OR and

    P(i) = 1 - prod_k (1 - q_k).

Splitting that total among the channels is not arithmetic -- the channels
overlap, since two can fail at once, and any split has to decide how to
treat the overlap. Three answers were available:

- **Proportional**, q_k / sum(q). Intuitive and wrong: it ignores the
  structure entirely and does not reduce to the right answer when one
  channel is certain.
- **Sequential**, q_k * prod_{j<k} (1 - q_j), crediting each channel with the
  cases where it fails first. Exact and cheap, but the answer depends on the
  order the channels happen to be listed in, which is an artefact of the
  edge list.
- **Shapley**, the average of the sequential split over every ordering. It
  is the unique split that is efficient (the parts sum to P(i)), symmetric
  (equal channels get equal credit), and null (a channel that cannot fail
  gets nothing). Those are exactly the properties an attribution needs if
  anyone is going to defend a number derived from it.

Shapley is used, and it is computed exactly rather than sampled. For this
structure the marginal contribution of channel k to a coalition S is
q_k * prod_{j in S} (1 - q_j), so

    phi_k = q_k * E_pi [ prod_{j before k} (1 - q_j) ].

Giving each channel a uniform random time and ordering by it, every other
channel precedes k independently with probability t given k's time t, so the
expectation collapses to a one-dimensional integral:

    phi_k = q_k * integral_0^1 prod_{j != k} (1 - t*q_j) dt.

The integrand is a polynomial in t of degree (number of other channels), so
Gauss-Legendre quadrature evaluates it **exactly**, not approximately, with
enough nodes -- and in-degree in an infrastructure graph is small, so few
are needed. `test_attribution.py` checks the result against a brute-force
sum over all 2^n coalitions.

## Tracing back to a root

The split above is one hop. The share of i's failure that arrived via j is
itself caused by whatever caused j, so the attribution pushes back through
the graph until it lands on a channel that is nobody's fault but the flood's
-- a direct failure. That recursion is a linear system, solved iteratively
because the graph may contain cycles (ring mains, mutual backup).

The influence totals are computed without ever forming the asset-by-asset
matrix, which on a real city would be gigabytes. Each root's total downstream
damage falls out of one transposed vector iteration.

## What this is not

It is not `counterfactual_criticality`, and the two will disagree wherever
there is redundancy. Attribution decomposes the world as it is: it asks
which share of the observed failure flowed from where. Criticality asks a
different question -- what happens if this asset is hardened -- and the
answer accounts for backup paths picking up the load. An asset can be the
largest root cause and a poor hardening target, when something else fails
behind it anyway. Use attribution to explain, criticality to decide.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .network import AssetNetwork, PropagationResult

log = logging.getLogger(__name__)

MAX_ITERATIONS = 500
CONVERGENCE_TOL = 1e-12

#: Cap on quadrature nodes. Exact for in-degree below twice this; beyond it
#: the error is far under any uncertainty in the inputs, and an in-degree
#: that high does not occur in a distribution network.
MAX_QUADRATURE_NODES = 64


def shapley_split(channel_probs: np.ndarray) -> np.ndarray:
    """Divide a noisy-OR failure probability among its channels, exactly.

    Args:
        channel_probs: Independent failure probability of each channel.

    Returns:
        One value per channel, summing to `1 - prod(1 - channel_probs)`.
    """
    q = np.asarray(channel_probs, dtype=float)
    if q.size == 0:
        return q
    if np.any((q < 0) | (q > 1)):
        raise ValueError("channel probabilities must lie in [0, 1]")
    if q.size == 1:
        return q.copy()

    # The integrand has degree q.size - 1; an m-node Gauss-Legendre rule is
    # exact to degree 2m - 1, so this is an exact integral, not an estimate.
    nodes = min(MAX_QUADRATURE_NODES, max(2, (q.size + 2) // 2))
    x, w = np.polynomial.legendre.leggauss(nodes)
    t = 0.5 * (x + 1.0)  # map [-1, 1] to [0, 1]
    weights = 0.5 * w

    # (nodes, n): one minus t*q, for every node and channel.
    factors = 1.0 - np.outer(t, q)
    out = np.empty_like(q)
    for k in range(q.size):
        others = np.delete(factors, k, axis=1)
        out[k] = q[k] * float(weights @ np.prod(others, axis=1))
    return out


@dataclass
class Attribution:
    """One-hop attribution of each asset's failure to each of its causes.

    Attributes:
        direct: Share of each asset's failure probability owed to its own
            flooding, in `ids` order.
        via: `(downstream index, upstream index) -> amount`, the share
            arriving along each dependency.
        ids: Asset ids, in network order.
        service_loss: The propagated failure probability being decomposed.
    """

    direct: np.ndarray
    via: dict[tuple[int, int], float]
    ids: list[str]
    service_loss: np.ndarray

    def check(self, tol: float = 1e-9) -> float:
        """Largest gap between the parts and the whole they divide.

        Efficiency is the Shapley property this code could plausibly lose to
        a numerical slip, and it is the one that matters: if the parts do not
        sum to the total, every number downstream is a fiction.
        """
        totals = self.direct.copy()
        for (i, _), amount in self.via.items():
            totals[i] += amount
        gap = float(np.max(np.abs(totals - self.service_loss)))
        if gap > tol:
            log.warning("attribution does not sum to service loss: %.3g", gap)
        return gap


def attribute(
    network: AssetNetwork, result: PropagationResult
) -> Attribution:
    """Split every asset's failure probability among its immediate causes."""
    idx = network.index
    p = result.service_loss
    d = result.direct_loss

    incoming: list[list[tuple[int, float]]] = [[] for _ in range(network.n)]
    for dep in network.dependencies:
        incoming[idx(dep.downstream)].append(
            (idx(dep.upstream), dep.strength * dep.confidence)
        )

    direct = np.zeros(network.n)
    via: dict[tuple[int, int], float] = {}
    for i, ups in enumerate(incoming):
        channels = np.array([d[i]] + [p[j] * w for j, w in ups])
        parts = shapley_split(channels)
        direct[i] = parts[0]
        for (j, _), amount in zip(ups, parts[1:]):
            if amount > 0.0:
                via[(i, j)] = via.get((i, j), 0.0) + float(amount)

    return Attribution(
        direct=direct, via=via, ids=list(result.ids), service_loss=p.copy()
    )


def root_cause_influence(
    network: AssetNetwork,
    result: PropagationResult,
    attribution: Attribution | None = None,
) -> np.ndarray:
    """Total expected service loss each asset causes, itself included.

    The equivalent of the paper's Figure 2b, where marker size is the size of
    the cascade a root cause started. An asset's influence is its own direct
    failure plus everything that failure goes on to cause downstream.

    Computed by one transposed vector iteration rather than by forming the
    asset-by-asset attribution matrix, which for a four-thousand-asset study
    area would be gigabytes for a result that is read as a ranking.

    Returns:
        Expected number of assets lost because of each asset, in network
        order. Reads as "this many assets are out, in expectation, because
        this one flooded".
    """
    att = attribution if attribution is not None else attribute(network, result)
    p = result.service_loss

    # B[i][j] = share of i's failure arriving via j, per unit of j's failure.
    # Iterate w = 1 + B^T w, so w[j] counts j itself plus everything its
    # failure propagates into.
    edges: list[tuple[int, int, float]] = []
    for (i, j), amount in att.via.items():
        if p[j] > 0.0:
            edges.append((i, j, amount / p[j]))

    w = np.ones(network.n)
    for iteration in range(1, MAX_ITERATIONS + 1):
        new_w = np.ones(network.n)
        for i, j, b in edges:
            new_w[j] += b * w[i]
        delta = float(np.max(np.abs(new_w - w)))
        w = new_w
        if delta <= CONVERGENCE_TOL:
            break
    else:
        log.warning("influence iteration did not converge in %d sweeps",
                    MAX_ITERATIONS)

    return att.direct * w


@dataclass
class Cause:
    """One step in the explanation of why an asset lost service."""

    asset_id: str
    kind: str
    share: float
    """Fraction of the explained asset's failure probability from this path."""

    amount: float
    """Absolute probability mass from this path."""

    is_root: bool
    """True when this is a direct flood failure rather than a handover."""

    depth: int
    path: tuple[str, ...] = ()


@dataclass
class Explanation:
    """Why one asset lost service, ranked by how much each cause contributed."""

    asset_id: str
    kind: str
    service_loss: float
    direct_share: float
    causes: list[Cause] = field(default_factory=list)
    truncated: bool = False

    def text(self, limit: int = 6) -> str:
        """A readable account, for a terminal or a UI panel."""
        if self.service_loss <= 0.0:
            return f"{self.asset_id}: no service loss under this event."

        lines = [
            f"{self.asset_id} ({self.kind}) — service loss "
            f"{self.service_loss:.3f}",
        ]
        if self.direct_share > 0.001:
            lines.append(
                f"  {self.direct_share:>6.1%}  its own flooding"
            )
        roots = [c for c in self.causes if c.is_root and c.asset_id != self.asset_id]
        if not roots:
            lines.append("  no upstream cause; this asset is a root itself.")
            return "\n".join(lines)

        lines.append("  traced back to:")
        for cause in roots[:limit]:
            via = " <- ".join(cause.path[1:-1]) if len(cause.path) > 2 else ""
            lines.append(
                f"  {cause.share:>6.1%}  {cause.asset_id} ({cause.kind}) "
                f"flooding" + (f", via {via}" if via else "")
            )
        if len(roots) > limit:
            lines.append(f"  … and {len(roots) - limit} further root causes")
        if self.truncated:
            lines.append("  (search depth reached; shares may not sum to 1)")
        return "\n".join(lines)


def explain(
    network: AssetNetwork,
    result: PropagationResult,
    asset_id: str,
    attribution: Attribution | None = None,
    max_depth: int = 12,
    min_share: float = 0.001,
) -> Explanation:
    """Trace one asset's service loss back to the flooding that caused it.

    Walks the attribution backwards from `asset_id`, following each
    dependency in proportion to how much of the failure arrived along it,
    until the share lands on a direct flood failure or the search runs out of
    depth. Paths carrying less than `min_share` are not followed, which keeps
    a dense graph from producing an explanation nobody can read.

    Only the ancestors of this one asset are visited, so this is cheap even
    on a large network.
    """
    att = attribution if attribution is not None else attribute(network, result)
    idx = network.index
    i0 = idx(asset_id)
    total = float(result.service_loss[i0])

    explanation = Explanation(
        asset_id=asset_id,
        kind=network.assets[i0].kind,
        service_loss=total,
        direct_share=float(att.direct[i0] / total) if total > 0 else 0.0,
    )
    if total <= 0.0:
        return explanation

    upstream_of: dict[int, list[tuple[int, float]]] = {}
    for (i, j), amount in att.via.items():
        upstream_of.setdefault(i, []).append((j, amount))

    # Depth-first, carrying the share of the ORIGINAL asset's failure that
    # has flowed down this path.
    causes: list[Cause] = []
    stack: list[tuple[int, float, tuple[str, ...], int]] = [
        (i0, 1.0, (asset_id,), 0)
    ]
    while stack:
        node, share, path, depth = stack.pop()
        p_node = float(result.service_loss[node])
        if p_node <= 0.0 or share < min_share:
            continue

        direct_here = float(att.direct[node]) / p_node * share
        if direct_here >= min_share:
            causes.append(Cause(
                asset_id=network.ids()[node],
                kind=network.assets[node].kind,
                share=direct_here, amount=direct_here * total,
                is_root=True, depth=depth, path=path,
            ))

        if depth >= max_depth:
            explanation.truncated = True
            continue
        for j, amount in upstream_of.get(node, []):
            handover = amount / p_node * share
            if handover < min_share:
                continue
            up_id = network.ids()[j]
            if up_id in path:  # a cycle; the share already counted here
                continue
            causes.append(Cause(
                asset_id=up_id, kind=network.assets[j].kind,
                share=handover, amount=handover * total,
                is_root=False, depth=depth + 1, path=path + (up_id,),
            ))
            stack.append((j, handover, path + (up_id,), depth + 1))

    # Merge repeated roots reached by different paths, then rank.
    merged: dict[str, Cause] = {}
    for cause in causes:
        if not cause.is_root:
            continue
        existing = merged.get(cause.asset_id)
        if existing is None:
            merged[cause.asset_id] = cause
        else:
            merged[cause.asset_id] = Cause(
                asset_id=cause.asset_id, kind=cause.kind,
                share=existing.share + cause.share,
                amount=existing.amount + cause.amount,
                is_root=True, depth=min(existing.depth, cause.depth),
                path=existing.path if len(existing.path) <= len(cause.path)
                else cause.path,
            )
    explanation.causes = sorted(
        merged.values(), key=lambda c: c.share, reverse=True
    )
    return explanation


def influence_table(
    network: AssetNetwork,
    result: PropagationResult,
    top: int = 15,
    attribution: Attribution | None = None,
) -> list[dict]:
    """Root causes ranked by the size of the cascade each one starts.

    The tabular form of the paper's root-cause map. `assets_lost` is in
    expected assets: a value of 8.0 means that asset's own flooding accounts,
    in expectation, for eight assets losing service including itself.
    """
    att = attribution if attribution is not None else attribute(network, result)
    influence = root_cause_influence(network, result, att)
    order = np.argsort(influence)[::-1][:top]
    return [
        {
            "asset_id": network.ids()[i],
            "kind": network.assets[i].kind,
            "sector": network.assets[i].sector,
            "direct_failure": float(result.direct_loss[i]),
            "own_service_loss": float(result.service_loss[i]),
            "assets_lost": float(influence[i]),
            "caused_elsewhere": float(influence[i] - att.direct[i]),
        }
        for i in order
        if influence[i] > 0.0
    ]
