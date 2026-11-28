"""Cascade-aware extension to the RBE Method of CWA 18284:2026.

The published method is implemented in `method.py` and `normalise.py`. The
extension -- dependency propagation and antecedent-conditioned exposure --
lives in `network.py` and `hydrology.py`. See ATTRIBUTION.md for which is
which, and docs/METHOD_MAPPING.md for a clause-by-clause map.
"""

from .hydrology import RainfallEvent, flood_field
from .method import Assessment, Issue, MacroCategory, RiskCategory, risk_value
from .network import Asset, AssetNetwork, Dependency, propagate
from .synthetic import build_city

__version__ = "0.1.0"
__all__ = [
    "Assessment",
    "Asset",
    "AssetNetwork",
    "Dependency",
    "Issue",
    "MacroCategory",
    "RainfallEvent",
    "RiskCategory",
    "build_city",
    "flood_field",
    "propagate",
    "risk_value",
]
