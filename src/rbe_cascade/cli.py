"""Command-line entry point: run all three comparisons and write outputs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import attribution, plotting, receptors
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
    # The city list comes from `cities.CITIES` rather than being written out
    # here, so that a command the UI prints is always a command this parser
    # accepts. A UI that emits an invocation argparse rejects is the drift the
    # "UI emits commands, CLI executes them" rule exists to prevent.
    from .cities import CITIES

    parser.add_argument(
        "--city", choices=("synthetic", *sorted(CITIES)), default="synthetic",
        help=(
            "synthetic (no network needed), or an open-data city. Only paris "
            "is wired to the full pipeline; the others are fetchable and "
            "pre-flightable via --ui"
        ),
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
        "--ui", action="store_true",
        help="serve the local web UI: map study-area picker and live pre-flight",
    )
    parser.add_argument("--port", type=int, default=8765,
                        help="--ui: port to listen on (localhost only)")
    parser.add_argument("--no-browser", action="store_true",
                        help="--ui: do not open a browser")
    parser.add_argument(
        "--find-area", action="store_true",
        help=(
            "step A1 of docs/ACTIVATION_PLAN.md: tile --bbox into candidate "
            "study areas, score each on elevation relief, and print the ones "
            "where a flood could actually activate the cascade"
        ),
    )
    parser.add_argument(
        "--tiles", type=int, default=4,
        help="--find-area: split the bounding box into N x N candidates",
    )
    parser.add_argument(
        "--sample", type=int, default=120,
        help="--find-area: assets sampled per candidate tile",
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
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="log every outbound request URL, so what is contacted is visible",
    )
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--samples", type=int, default=400,
                        help="Monte Carlo samples for topology confidence")
    args = parser.parse_args(argv)

    if args.bbox and (args.bbox[0] >= args.bbox[2] or args.bbox[1] >= args.bbox[3]):
        parser.error("--bbox: LON_MIN must be < LON_MAX and LAT_MIN < LAT_MAX")

    out = args.outputs
    out.mkdir(parents=True, exist_ok=True)

    if args.ui:
        from .server import serve
        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(levelname)s %(name)s: %(message)s", force=True,
        )
        from .paris import describe_sources
        print(describe_sources())
        print()
        return serve(port=args.port, open_browser=not args.no_browser)

    if args.diagnose or args.find_area or args.city == "paris":
        from .paris import describe_sources
        print(describe_sources())
        print()

    if args.diagnose:
        return _diagnose(args)

    if args.find_area:
        return _find_area(args)

    if args.annex_d:
        if args.city != "synthetic":
            parser.error(
                f"--annex-d and --city {args.city} cannot be combined. Annex D "
                "B2.4 needs a ROAD network, and no road dataset is wired up "
                "yet; --annex-d always runs on the synthetic road grid. Run "
                "the two separately."
            )
        return _annex_d(args)

    if args.city not in ("synthetic", "paris"):
        # Reachable because --city accepts every key in CITIES, which is what
        # keeps the UI's printed commands valid. Say what is missing instead
        # of running a Paris dataset identifier against another publisher.
        from .cities import get_city

        spec = get_city(args.city)
        print(
            f"{spec.name} is declared ({spec.protocol.value}, topology "
            f"{spec.topology.value}, "
            f"binding {'verified' if spec.verified else 'UNVERIFIED'}) but not "
            f"wired to the full pipeline.\n\n"
            f"What is missing: build_paris_network assembles substations, "
            f"cabinets and an elevation pass using Paris dataset identifiers. "
            f"Generalising it needs {spec.name}'s collection identifiers "
            f"confirmed first.\n\n"
            f"What works today for {spec.name}:\n"
            f"  rbe-cascade --ui    then pick it, discover its collections,\n"
            f"                      load an area and read the pre-flight\n\n"
            f"{spec.notes}",
            file=sys.stderr,
        )
        return 2

    if args.city == "paris":
        from .paris import SEINE_CORRIDOR, BoundingBox, build_paris_network

        logging.basicConfig(
            level=logging.DEBUG if args.verbose else logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
            force=True,
        )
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

    # 1b. Root causes: which flooded asset is responsible for what.
    #     Reported alongside the hardening table below rather than in place
    #     of it, because the two answer different questions and disagree
    #     wherever there is redundancy -- see attribution.py.
    att = attribution.attribute(city, result.propagation)
    influence = attribution.influence_table(city, result.propagation, top=8)
    if influence:
        influence_df = pd.DataFrame(influence)
        influence_df.to_csv(out / "root_causes.csv", index=False)
        print("\nroot causes, by the size of the cascade each one starts:")
        print(f"  {'asset':<26} {'kind':<15} {'floods':>7} {'assets lost':>12}"
              f" {'elsewhere':>10}")
        for row in influence[:6]:
            print(f"  {row['asset_id']:<26} {row['kind']:<15} "
                  f"{row['direct_failure']:>7.2f} {row['assets_lost']:>12.2f} "
                  f"{row['caused_elsewhere']:>10.2f}")

        # The single most-affected downstream asset, explained. This is the
        # question a city engineer asks first and the published method
        # cannot answer at all.
        worst = int(np.argmax(result.propagation.cascade_contribution))
        if result.propagation.cascade_contribution[worst] > 0.01:
            print()
            print(attribution.explain(
                city, result.propagation, city.ids()[worst], att
            ).text())

    # 1c. Who is affected. Everything above counts assets; CWA 18284:2026
    #     assesses exposed elements, and a lamp is one only in the thin
    #     sense that it is property.
    impact = receptors.impact_summary(city, result.propagation)
    if impact.get("n_receptors"):
        print("\nwho loses service:")
        print(receptors.impact_text(impact))
        pd.DataFrame(impact["by_kind"]).to_csv(
            out / "receptor_impact.csv", index=False
        )
        if influence:
            who = receptors.who_is_affected_by(
                city, result.propagation, influence[0]["asset_id"], att
            )
            if who["n_receptors_affected"]:
                people = (
                    f", about {who['expected_people_affected']:.0f} people"
                    if who["expected_people_affected"] is not None else ""
                )
                print(f"\n  {who['root']} alone accounts for "
                      f"{who['expected_receptors_lost']:.1f} of them"
                      f"{people}:")
                for row in who["receptors"][:4]:
                    print(f"    {row['receptor']:<24} {row['kind']:<18} "
                          f"{row['share_from_this_root']:.0%} of its failure")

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
    # Both objectives, because they disagree and only one carries the
    # (1 - 1/e) guarantee. Greedy maximises service loss removed; response
    # effectiveness is computed on the CWA Overall Risk Value, where a Macro
    # Category of four care homes weighs as much as one of two hundred
    # lamps. Printing only the second makes a correct selection look broken.
    print(f"\nhardening {args.budget} assets:")
    print(f"  {'strategy':<24} {'response eff.':>14} {'residual':>10}"
          f" {'service loss removed':>22}")
    for row in interventions.rows:
        print(f"  {row['strategy']:<24} {row['relative_pct']:>13.1f}% "
              f"{row['residual_risk']:>10.4f} "
              f"{row['service_loss_removed']:>22.3f}")

    best_rv = max(interventions.rows, key=lambda r: r["relative_pct"])
    best_loss = max(interventions.rows, key=lambda r: r["service_loss_removed"])
    if best_rv["strategy"] != best_loss["strategy"]:
        print(f"  The two objectives disagree: {best_loss['strategy']!r} "
              f"removes the most expected service loss, which is what the "
              f"greedy bound covers, while {best_rv['strategy']!r} scores "
              f"higher on the weighted Risk Value. Neither is wrong; they "
              f"are answers to different questions.")

    figures = [
        plotting.plot_network(city, result, out / "network.png"),
        plotting.plot_sector_comparison(result, out / "sector_comparison.png"),
        plotting.plot_antecedent(sweep, out / "antecedent.png"),
        plotting.plot_confidence(result, city, out / "confidence.png"),
        plotting.plot_interventions(interventions, out / "interventions.png"),
    ]
    # Counted rather than written out: a hardcoded total goes stale the
    # first time a table is added, which is exactly what happened.
    tables = sorted(
        p.name for p in out.glob("*.csv") if p.name != "annex_d_b2_4.csv"
    )
    print(f"\nwrote {len(figures)} figures and {len(tables)} tables to {out}/")
    return 0


def _find_area(args) -> int:
    """Step A1: choose a study area on elevation rather than by eye.

    The cascade can only activate where a plausible flood submerges an
    upstream asset, and that needs terrain relief. A flat square floods all
    at once or not at all under a planar fill, so it is rejected however
    low-lying it is.

    Each candidate tile is scored on two numbers from the plan: the
    interquartile elevation spread, which must be at least 3 m, and how far
    the 15th percentile sits below the median, which must be at least 1.5 m.
    Survivors are ranked by 15th-percentile elevation, lowest first.
    """
    import numpy as np

    from .paris import (
        LIGHTING_DATASET,
        SEINE_CORRIDOR,
        BoundingBox,
        attach_elevations,
        fetch_records,
        lamps_to_assets,
    )

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
    outer = BoundingBox(*args.bbox) if args.bbox else SEINE_CORRIDOR
    n = max(1, args.tiles)
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    lon_edges = np.linspace(outer.lon_min, outer.lon_max, n + 1)
    lat_edges = np.linspace(outer.lat_min, outer.lat_max, n + 1)

    print(f"step A1 — study-area search inside {outer}")
    print(f"{n}x{n} = {n * n} candidate tiles, up to {args.sample} assets each")
    print("acceptance: IQR spread >= 3.0 m AND (median - p15) >= 1.5 m\n")

    rows = []
    for i in range(n):
        for j in range(n):
            tile = BoundingBox(
                lon_min=float(lon_edges[i]), lat_min=float(lat_edges[j]),
                lon_max=float(lon_edges[i + 1]), lat_max=float(lat_edges[j + 1]),
            )
            label = f"t{i}{j}"
            try:
                records = fetch_records(
                    LIGHTING_DATASET, tile, max_records=args.sample,
                    cache_dir=cache_dir,
                )
            except RuntimeError as exc:
                print(f"  {label}: unreachable — {exc}")
                continue

            assets = lamps_to_assets(records, tile)
            if len(assets) < 40:
                print(f"  {label}: only {len(assets)} assets, skipped")
                continue

            located = attach_elevations(
                assets, cache_path=cache_dir / "elevations.json"
            )
            if len(located) < 40:
                print(f"  {label}: only {len(located)} with elevation, skipped")
                continue

            z = np.array([a.elevation for a in located])
            p15, p25, p50, p75 = np.percentile(z, [15, 25, 50, 75])
            spread = float(p75 - p25)
            below = float(p50 - p15)
            ok = spread >= 3.0 and below >= 1.5
            rows.append({
                "tile": label, "bbox": tile, "n": len(located),
                "p15": float(p15), "median": float(p50),
                "iqr_spread": spread, "median_minus_p15": below, "accept": ok,
            })
            print(f"  {label}: {len(located):4d} assets  "
                  f"p15 {p15:6.2f} m  median {p50:6.2f} m  "
                  f"IQR {spread:5.2f} m  drop {below:5.2f} m  "
                  f"{'ACCEPT' if ok else 'reject'}")

    if not rows:
        print("\nNo tile returned usable data. Check network access and the "
              "outer bounding box.")
        return 1

    table = pd.DataFrame([{k: v for k, v in r.items() if k != "bbox"}
                          for r in rows])
    out = args.outputs
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "study_area_search.csv", index=False)

    accepted = sorted(
        [r for r in rows if r["accept"]], key=lambda r: r["p15"]
    )
    print()
    if not accepted:
        best = max(rows, key=lambda r: r["iqr_spread"])
        print("NO TILE MEETS THE CRITERION.")
        print(f"  Flattest-but-best was {best['tile']} with "
              f"{best['iqr_spread']:.2f} m IQR spread "
              f"(need 3.0) and a {best['median_minus_p15']:.2f} m drop "
              f"to p15 (need 1.5).")
        print("  This is the failure the plan flagged as most likely: central")
        print("  Paris may lack the relief a planar fill needs. Options, in")
        print("  order: widen --bbox to include more varied ground; raise")
        print("  --tiles for a finer search; or replace the planar fill with")
        print("  published TRI depth surfaces, which do not need relief to")
        print("  produce a structured footprint.")
        return 2

    print(f"{len(accepted)} tile(s) accepted. Best first:\n")
    for rank, r in enumerate(accepted[:5], start=1):
        b = r["bbox"]
        print(f"  {rank}. {r['tile']}  p15 {r['p15']:.2f} m  "
              f"IQR {r['iqr_spread']:.2f} m  {r['n']} assets sampled")
        print(f"     --bbox {b.lon_min:.4f} {b.lat_min:.4f} "
              f"{b.lon_max:.4f} {b.lat_max:.4f}")

    best = accepted[0]["bbox"]
    print("\nNext step — fetch every asset in the winning tile and run it:")
    print(f"  rbe-cascade --city paris --max-lamps 100000 \\")
    print(f"      --bbox {best.lon_min:.4f} {best.lat_min:.4f} "
          f"{best.lon_max:.4f} {best.lat_max:.4f}")
    print(f"\nwrote study_area_search.csv to {out}/")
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

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )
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
