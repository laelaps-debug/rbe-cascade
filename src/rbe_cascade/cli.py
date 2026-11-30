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
    parser.add_argument(
        "--annex-d", action="store_true",
        help=(
            "assess CWA 18284 Annex D Key Risk Category B2.4 (road transport "
            "network) with a sensitivity sweep over flood level"
        ),
    )
    parser.add_argument(
        "--diagnose", action="store_true",
        help=(
            "report each source's live schema and record counts without "
            "running the model; use when a source returns nothing"
        ),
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

    if args.diagnose:
        return _diagnose(args)

    if args.annex_d:
        return _annex_d(args)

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

    diagnostic = result.cascade_diagnostic(city)
    if diagnostic:
        print(f"\n{diagnostic}")
    else:
        extra = result.propagation.cascade_contribution
        dry_but_lost = ((~result.field.wet_mask) & (extra > 0.25)).sum()
        print(f"\n{dry_but_lost} assets outside the flood footprint have a "
              f"service-loss probability above 0.25 through dependency alone.")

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


def _annex_d(args) -> int:
    """Assess Annex D B2.4 across a range of flood levels.

    A sweep rather than a single scenario, because B2.4.v2 does not respond
    smoothly: redundancy fails in jumps, so a lone flood level can land
    either side of a cliff and look like a precise answer.
    """
    import numpy as np

    from .annex_d import DEVIATIONS, assess_b2_4
    from .method import risk_value
    from .plotting import plot_annex_d
    from .roads import synthetic_grid

    out = args.outputs
    out.mkdir(parents=True, exist_ok=True)

    roads = synthetic_grid()
    # Urban area of the grid's own footprint, for the B2.4-e1 denominator.
    span_km = 11 * 300.0 / 1000.0
    urban_area_km2 = span_km**2

    print("CWA 18284:2026 Annex D, Table D.2 (Floods)")
    print("Key Risk Category B2.4 — Damage risk for road transport network\n")
    print(f"road network: {len(roads.segments)} segments, "
          f"{roads.total_length_m / 1000:.1f} km over {urban_area_km2:.1f} km²")
    print(f"critical connections: {len(roads.critical_segments())} segments, "
          f"{roads.critical_length_m() / 1000:.1f} km")

    levels = np.arange(29.5, 43.5, 0.5)
    rows = []
    for level in levels:
        assessment = assess_b2_4(roads, float(level), urban_area_km2)
        category = assessment.risk_category()
        raw = {r.code: r.raw for r in
               assessment.exposure.results + assessment.vulnerability.results}
        ev = category.exposure_value()
        vv = category.vulnerability_value()
        rows.append({
            "flood_level_m": float(level),
            "B2.4.v2_pct": raw["B2.4.v2"],
            "B2.4-e1_m_per_km2": raw["B2.4-e1"],
            "B2.4-e2_pct": raw["B2.4-e2"],
            "exposure_value": ev,
            "vulnerability_value": vv,
            "vulnerability_coverage": assessment.vulnerability.coverage,
            "risk_value_at_hv_0.6": risk_value(0.6, ev, vv),
        })

    table = pd.DataFrame(rows)
    table.to_csv(out / "annex_d_b2_4.csv", index=False)

    mid = assess_b2_4(roads, 34.5, urban_area_km2)
    print()
    print(mid.report())

    jumps = table["B2.4.v2_pct"].diff().abs()
    biggest = int(jumps.idxmax())
    print(f"largest single-step change in B2.4.v2: "
          f"{jumps[biggest]:.1f} percentage points for a "
          f"{levels[1] - levels[0]:.1f} m rise in flood level, at "
          f"{table['flood_level_m'][biggest]:.1f} m.")
    print("B2.4.v2 is a connectivity indicator, so it steps rather than "
          "slopes. A single flood level is not a safe basis for it.")

    print("\nDeviations from the published text:")
    for note in DEVIATIONS:
        print(f"  - {note}")

    figure = plot_annex_d(table, out / "annex_d_b2_4.png")
    print(f"\nwrote {figure.name} and annex_d_b2_4.csv to {out}/")
    return 0


def _diagnose(args) -> int:
    """Probe each source twice: unfiltered, then inside the bounding box.

    A source returning zero rows has two very different causes, and the
    difference is the whole diagnosis. Rows unfiltered but none in the box
    means the geofilter field is wrong or the area genuinely has none of
    that asset. Zero either way means the dataset identifier is wrong.
    """
    from .paris import (
        ENEDIS_API,
        LIGHTING_DATASET,
        PARIS_API,
        SEINE_CORRIDOR,
        SIGNALS_DATASET,
        SUBSTATION_DATASET,
        BoundingBox,
        _coerce_point,
        describe_schema,
        fetch_records,
        resolve_geo_field,
        search_catalog,
    )

    logging.basicConfig(level=logging.WARNING)
    bbox = BoundingBox(*args.bbox) if args.bbox else SEINE_CORRIDOR
    sources = [
        ("Ville de Paris · lighting", LIGHTING_DATASET, PARIS_API),
        ("Ville de Paris · signals", SIGNALS_DATASET, PARIS_API),
        ("Enedis · HTA/BT substations", SUBSTATION_DATASET, ENEDIS_API),
    ]

    for label, dataset, base in sources:
        print(f"\n{'=' * 68}\n{label}\n  dataset: {dataset}\n  host:    {base}")
        try:
            unfiltered = fetch_records(dataset, None, base=base, max_records=3,
                                       cache_dir=None)
        except RuntimeError as exc:
            print(f"  UNREACHABLE: {exc}")
            continue

        print(f"  unfiltered: {len(unfiltered)} row(s) returned")
        if not unfiltered:
            matches = search_catalog(base, dataset.split("-")[0])
            print("  >>> dataset returned nothing at all. Candidates on this "
                  "portal:")
            for entry in matches:
                print(f"        {entry['dataset_id']}  "
                      f"({entry['records']} rows)  {entry['title']}")
            continue

        point = _coerce_point(unfiltered[0])
        print(f"  geometry parsed from first row: {point}")
        geo_field = resolve_geo_field(dataset, base)
        print(f"  geometry column resolved to:    {geo_field!r}")
        if geo_field is None:
            print("  >>> no recognisable geometry column, so in_bbox cannot "
                  "work. Geo-ish columns present:",
                  [k for k in unfiltered[0] if "geo" in k.lower()
                   or "coord" in k.lower()] or "NONE")
        print("  " + describe_schema(unfiltered, n=1).replace("\n", "\n  "))

        try:
            inside = fetch_records(dataset, bbox, base=base, max_records=3,
                                   cache_dir=None, geo_field=geo_field)
            print(f"  inside {bbox}: {len(inside)} row(s)")
            if not inside:
                print("  >>> rows exist but none in the box, and the geometry "
                      "column is correct. This area genuinely has none of "
                      "this asset in this dataset.")
        except RuntimeError as exc:
            print(f"  geofilter FAILED: {exc}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
