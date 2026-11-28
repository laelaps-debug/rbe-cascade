"""Command-line entry point: run all three comparisons and write outputs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from . import plotting
from .hydrology import RainfallEvent
from .pipeline import antecedent_sweep, compare, compare_interventions
from .synthetic import build_city


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rbe-cascade",
        description=(
            "Cascade-aware extension to the RBE Method of CWA 18284:2026, "
            "demonstrated on a synthetic city."
        ),
    )
    parser.add_argument(
        "--city", choices=("synthetic", "paris"), default="synthetic",
        help="synthetic (no network needed) or paris (Ville de Paris open data)",
    )
    parser.add_argument(
        "--bbox", type=float, nargs=4, metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
        help="study area for --city paris; defaults to the Seine corridor",
    )
    parser.add_argument(
        "--max-lamps", type=int, default=4000,
        help="cap on lighting rows fetched for --city paris",
    )
    parser.add_argument(
        "--cabinet-assignments", type=Path,
        help=(
            "CSV with asset_id,cabinet_id — a real lamp-to-cabinet table if "
            "the Ville de Paris releases COD_ARMOIRE; replaces inference"
        ),
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("data/cache"),
        help="where fetched records and elevations are cached",
    )
    parser.add_argument("--rainfall-mm", type=float, default=62.0)
    parser.add_argument("--duration-h", type=float, default=6.0)
    parser.add_argument(
        "--soil-moisture", type=float, default=0.82,
        help="antecedent saturation fraction for the headline event",
    )
    parser.add_argument("--budget", type=int, default=8,
                        help="assets hardened in the intervention comparison")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--samples", type=int, default=400,
                        help="Monte Carlo samples for topology confidence")
    args = parser.parse_args(argv)

    out = args.outputs
    out.mkdir(parents=True, exist_ok=True)

    if args.city == "paris":
        from .paris import SEINE_CORRIDOR, BoundingBox, build_paris_network

        logging.basicConfig(level=logging.INFO,
                            format="%(levelname)s %(name)s: %(message)s")
        bbox = BoundingBox(*args.bbox) if args.bbox else SEINE_CORRIDOR
        print(f"fetching Ville de Paris open data for {bbox}")
        city = build_paris_network(
            bbox=bbox,
            cache_dir=args.cache_dir,
            max_lamps=args.max_lamps,
            cabinet_assignments=args.cabinet_assignments,
        )
        inferred = any("inferred" in a.id for a in city.assets)
        print(
            "\nNOTE: lamp-to-cabinet topology is "
            + ("INFERRED, not surveyed — the open export omits COD_ARMOIRE. "
               "Read the confidence bands, not the point estimate."
               if inferred else "loaded from a supplied assignment table.")
        )
        print("Contains Ville de Paris data under ODbL; any derived database "
              "you redistribute inherits that licence.\n")
    else:
        city = build_city(seed=args.seed)

    print(f"city: {city.n} assets, {len(city.dependencies)} dependencies, "
          f"cycles={city.has_cycle()}")
    for sector, assets in sorted(city.by_sector().items()):
        print(f"  {sector}: {len(assets)}")

    event = RainfallEvent(
        name=f"{args.rainfall_mm:.0f} mm / {args.duration_h:.0f} h",
        depth_mm=args.rainfall_mm,
        duration_h=args.duration_h,
        soil_moisture=args.soil_moisture,
    )

    # 1. Cascade vs independent assessment.
    result = compare(city, event, n_confidence_samples=args.samples, seed=args.seed)
    table = pd.DataFrame(result.table())
    table.to_csv(out / "comparison.csv", index=False)

    print(f"\nevent: {event.name}, antecedent SM {event.soil_moisture:.2f}")
    print(f"  curve number {result.field.curve_number:.1f} "
          f"(AMC II would be 80.0)")
    print(f"  runoff {result.field.runoff_mm:.1f} mm "
          f"({result.field.runoff_fraction * 100:.0f}% of rainfall)")
    print(f"  assets in footprint: {int(result.field.wet_mask.sum())} of {city.n}")
    print(f"  propagation converged in {result.propagation.iterations} iterations")
    print("\nRisk Values:")
    print(table.to_string(index=False,
                          formatters={c: "{:.4f}".format
                                      for c in table.columns[1:]}))

    extra = result.propagation.cascade_contribution
    dry_but_lost = (
        (~result.field.wet_mask) & (extra > 0.25)
    ).sum()
    print(f"\n{dry_but_lost} assets outside the flood footprint have a service-loss "
          f"probability above 0.25 through dependency alone.")

    # 2. Antecedent moisture sweep.
    sweep = antecedent_sweep(city, depth_mm=args.rainfall_mm,
                             duration_h=args.duration_h)
    sweep_df = pd.DataFrame(sweep.rows)
    sweep_df.to_csv(out / "antecedent_sweep.csv", index=False)
    spread = sweep.spread()
    print(f"\nsame storm across antecedent soil moisture 0.10 to 0.95: "
          f"Overall Risk Value {spread['min']:.4f} to {spread['max']:.4f} "
          f"({spread['ratio']:.1f}x)")

    # 3. Intervention targeting.
    interventions = compare_interventions(city, event, budget=args.budget)
    interventions_df = pd.DataFrame(interventions.rows)
    interventions_df.to_csv(out / "interventions.csv", index=False)
    print(f"\nhardening {args.budget} assets:")
    for row in interventions.rows:
        print(f"  {row['strategy']:<24} "
              f"response effectiveness {row['relative_pct']:5.1f}%  "
              f"residual {row['residual_risk']:.4f}")

    figures = [
        plotting.plot_network(city, result, out / "network.png"),
        plotting.plot_sector_comparison(result, out / "sector_comparison.png"),
        plotting.plot_antecedent(sweep, out / "antecedent.png"),
        plotting.plot_confidence(result, city, out / "confidence.png"),
        plotting.plot_interventions(interventions, out / "interventions.png"),
    ]
    print(f"\nwrote {len(figures)} figures and 3 tables to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
