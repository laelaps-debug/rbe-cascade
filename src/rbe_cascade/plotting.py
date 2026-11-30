"""Figures. Every one carries a notice that the data is synthetic."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .network import AssetNetwork  # noqa: E402
from .pipeline import (  # noqa: E402
    AntecedentResult,
    ComparisonResult,
    InterventionResult,
)

SYNTHETIC = "SYNTHETIC DATA — invented city, not a measurement"
KIND_MARKER = {
    "substation": ("s", 90),
    "feeder_cabinet": ("D", 42),
    "comms_node": ("^", 55),
    "traffic_signal": ("v", 26),
    "cctv": ("P", 26),
    "streetlight": ("o", 12),
}


def _note(fig):
    fig.text(0.99, 0.01, SYNTHETIC, ha="right", va="bottom", fontsize=7,
             color="#b00020", weight="bold")


def plot_network(
    network: AssetNetwork, result: ComparisonResult, out: Path
) -> Path:
    """The city, the flood footprint, and where service is lost.

    The left panel is what direct physical assessment sees; the right is what
    the dependency graph adds. Assets coloured on the right but not the left
    are dry, undamaged, and out of service.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)
    xs = np.array([a.x for a in network.assets])
    ys = np.array([a.y for a in network.assets])
    kinds = [a.kind for a in network.assets]

    for ax, values, title in (
        (axes[0], result.propagation.direct_loss, "Direct physical susceptibility"),
        (axes[1], result.propagation.service_loss, "Service loss including cascade"),
    ):
        wet = result.field.wet_mask
        ax.scatter(xs[wet], ys[wet], s=140, c="#cfe3f7", marker="o",
                   linewidths=0, zorder=1, label="in flood footprint")
        for kind, (marker, size) in KIND_MARKER.items():
            sel = np.array([k == kind for k in kinds])
            if not sel.any():
                continue
            ax.scatter(xs[sel], ys[sel], c=values[sel], s=size, marker=marker,
                       cmap="inferno_r", vmin=0, vmax=1, edgecolors="#333",
                       linewidths=0.3, zorder=2, label=kind)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("metres east")
        ax.set_aspect("equal")
    axes[0].set_ylabel("metres north")

    mappable = plt.cm.ScalarMappable(cmap="inferno_r",
                                     norm=plt.Normalize(vmin=0, vmax=1))
    cbar = fig.colorbar(mappable, ax=axes, orientation="horizontal",
                        fraction=0.05, pad=0.09)
    cbar.set_label("probability of loss")
    axes[1].legend(loc="upper right", fontsize=7, framealpha=0.9, markerscale=0.8)
    fig.suptitle(
        f"{result.event.name} — antecedent soil moisture "
        f"{result.event.soil_moisture:.2f}",
        fontsize=13,
    )
    _note(fig)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_sector_comparison(result: ComparisonResult, out: Path) -> Path:
    """Published method against cascade-aware, by Macro Category."""
    rows = [r for r in result.table() if r["entity"].count("/") == 1]
    labels = [r["entity"].split("/")[-1] for r in rows]
    base = [r["published_method"] for r in rows]
    casc = [r["cascade_aware"] for r in rows]

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 1.1 * len(labels) + 2.6))
    ax.barh(y - 0.2, base, height=0.38, color="#6b7a8f", label="CWA 18284 as published")
    ax.barh(y + 0.2, casc, height=0.38, color="#c1462f", label="with cascade indicator")
    for i, (b, c) in enumerate(zip(base, casc)):
        ax.text(max(b, c) + 0.008, i, f"+{(c - b):.3f}", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Macro Category Risk Value  (equation 8)")
    ax.set_xlim(0, max(casc + base) * 1.22)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Dependency raises assessed risk unevenly across sectors")
    ax.grid(axis="x", linestyle="--", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    _note(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_antecedent(result: AntecedentResult, out: Path) -> Path:
    """Identical storm, varying antecedent soil moisture."""
    sm = [r["soil_moisture"] for r in result.rows]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.plot(sm, [r["runoff_fraction"] for r in result.rows], marker="o",
             color="#2a6f97")
    ax1.set_ylabel("runoff fraction")
    ax1.set_title("Same 62 mm storm, different antecedent soil moisture")
    ax1.grid(linestyle="--", linewidth=0.3, alpha=0.6)
    ax1b = ax1.twinx()
    ax1b.plot(sm, [r["assets_in_footprint"] for r in result.rows], marker="s",
              linestyle="--", color="#8c8c8c")
    ax1b.set_ylabel("assets in footprint", color="#8c8c8c")

    ax2.plot(sm, [r["baseline_overall_risk"] for r in result.rows], marker="o",
             color="#6b7a8f", label="CWA 18284 as published")
    ax2.plot(sm, [r["cascade_overall_risk"] for r in result.rows], marker="s",
             color="#c1462f", label="with cascade indicator")
    ax2.set_xlabel("antecedent soil moisture (saturation fraction)")
    ax2.set_ylabel("Overall Risk Value  (equation 10)")
    ax2.legend(frameon=False)
    ax2.grid(linestyle="--", linewidth=0.3, alpha=0.6)

    fig.tight_layout()
    _note(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_confidence(result: ComparisonResult, network: AssetNetwork,
                    out: Path, top_n: int = 30) -> Path:
    """How much of the cascade result rests on inferred topology."""
    order = np.argsort(result.propagation.service_loss)[::-1][:top_n]
    ids = [network.ids()[i] for i in order]
    p50 = result.bands["p50"][order]
    lo = result.bands["p5"][order]
    hi = result.bands["p95"][order]
    direct = result.propagation.direct_loss[order]

    y = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(10, 0.3 * len(ids) + 3))
    ax.hlines(y, lo, hi, color="#c9ced6", linewidth=5,
              label="5th–95th percentile over sampled topologies")
    ax.plot(p50, y, "o", color="#c1462f", markersize=5, label="median service loss")
    ax.plot(direct, y, "|", color="#2a6f97", markersize=9,
            label="direct susceptibility only")
    ax.set_yticks(y, ids, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("probability of loss")
    ax.set_xlim(0, 1)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title(f"Top {len(ids)} assets by service loss, with topology uncertainty")
    ax.grid(axis="x", linestyle="--", linewidth=0.3, alpha=0.6)
    fig.tight_layout()
    _note(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_interventions(result: InterventionResult, out: Path) -> Path:
    """Two targeting strategies under the same budget."""
    labels = [r["strategy"] for r in result.rows]
    eff = [r["relative_pct"] for r in result.rows]
    residual = [r["residual_risk"] for r in result.rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.bar(labels, eff, color=["#6b7a8f", "#c1462f"], width=0.55)
    for i, v in enumerate(eff):
        ax1.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=10)
    ax1.set_ylabel("relative response effectiveness  (equation 18)")
    ax1.set_title(f"{result.rows[0]['assets_hardened']} assets hardened")
    ax1.grid(axis="y", linestyle="--", linewidth=0.3, alpha=0.6)

    ax2.bar(labels, residual, color=["#6b7a8f", "#c1462f"], width=0.55)
    ax2.axhline(result.baseline_risk, color="black", linestyle=":", linewidth=1,
                label="baseline risk")
    ax2.set_ylabel("residual risk  (equation 19)")
    ax2.set_title("What remains after the intervention")
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(axis="y", linestyle="--", linewidth=0.3, alpha=0.6)

    fig.tight_layout()
    _note(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_annex_d(table, out: Path) -> Path:
    """Annex D B2.4 indicators and the Risk Value across flood levels.

    The step shape is the subject of the figure, not a defect in it: a
    connectivity indicator has no gradient to plot, so the steps are drawn
    as steps rather than smoothed by a line through their midpoints.
    """
    levels = table["flood_level_m"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    ax1.step(levels, table["B2.4.v2_pct"], where="post", color="#8c2f39",
             linewidth=2, label="B2.4.v2 — critical length with no alternative")
    ax1.step(levels, table["B2.4-e2_pct"], where="post", color="#30638e",
             linewidth=2, linestyle="--",
             label="B2.4-e2 — road length at or below benchmark")
    ax1.set_ylabel("per cent  (both LIB)")
    ax1.set_ylim(-3, 103)
    ax1.legend(frameon=False, fontsize=9)
    ax1.grid(linestyle="--", linewidth=0.3, alpha=0.6)
    ax1.set_title("CWA 18284 Annex D B2.4 — road transport network, as specified")

    ax2.step(levels, table["exposure_value"], where="post", color="#4f772d",
             linewidth=2, label="Exposure Value (eq 5)")
    ax2.step(levels, table["vulnerability_value"], where="post", color="#8c2f39",
             linewidth=2, label="Vulnerability Value (eq 6)")
    ax2.step(levels, table["risk_value_at_hv_0.6"], where="post", color="#1d1d1d",
             linewidth=2.4, label="Risk Value (eq 7), HV held at 0.6")
    ax2.set_xlabel("flood elevation benchmark [m]")
    ax2.set_ylabel("normalised [0, 1]")
    ax2.set_ylim(-0.03, 1.03)
    ax2.legend(frameon=False, fontsize=9)
    ax2.grid(linestyle="--", linewidth=0.3, alpha=0.6)

    coverage = float(table["vulnerability_coverage"].iloc[0])
    fig.text(0.013, 0.012,
             f"Vulnerability from {coverage:.0%} of specified indicators "
             f"(B2.4.v1 needs a condition survey). Benchmarks are "
             f"contextualisation choices, not CWA values.",
             fontsize=7.5, color="#555")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    _note(fig)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
