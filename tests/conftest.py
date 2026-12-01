"""Shared test terrain.

The pre-flight and server tests both need assets whose elevations vary in a
known way, because every verdict in this package is a statement about where
something sits in an elevation distribution. Generating that terrain in one
place keeps the two suites talking about the same ground.
"""

import numpy as np

from rbe_cascade.network import Asset
from rbe_cascade.synthetic import SECTOR_TRANSPORT


def valley(n_assets, extent=2000.0, relief=12.0, seed=0):
    """Assets scattered over a valley floor rising to both sides.

    A valley rather than a plane because a planar fill over flat ground
    floods everything at once or nothing at all, which tests nothing: the
    verdict only means something where elevation has a spread.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, extent, n_assets)
    y = rng.uniform(0, extent, n_assets)
    across = np.abs(y - extent / 2) / (extent / 2)
    z = 26.0 + relief * across**1.6 + rng.normal(0, 0.3, n_assets)
    return [
        Asset(f"a{i}", "streetlight", float(x[i]), float(y[i]), float(z[i]),
              0.55, SECTOR_TRANSPORT)
        for i in range(n_assets)
    ]
