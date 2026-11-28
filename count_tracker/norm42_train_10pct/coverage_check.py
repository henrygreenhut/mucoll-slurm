#!/usr/bin/env python3
"""Training-pool coverage of COUNT and SIM events versus BIB occupancy.

memorization_check.py asks how close each generated hit sits to the training
pool.  This program asks the reverse question, point by point along the
occupancy scan: what fraction of training hits does one event reproduce?
For each training hit it finds the nearest hit of the event in the same
sensor; the hit is covered at radius r when that distance is below r.  Radii
are multiples of the training pool's median leave-one-out distance.

If the model restores real particle chains by reproducing its training hits,
generated coverage exceeds SIM coverage at equal per-sensor counts, and the
excess grows towards the occupancy at which one event holds about as many
hits as the training pool.  SIM events can contain training files: the
reused events were drawn from the full SIM bank, and the "training-disjoint"
fresh cohorts were selected through the misaligned Norm42 sidecar.  A leaked
SIM hit reproduces its training row only up to float32 rounding of x, y and
Edep (training positions went through a phi-rotation round trip), so leaks
are SIM hits within LEAK_TOLERANCE (scaled units) of a training row.  They
are removed in a separate "sim_unleaked" arm.

Each point also reports, per arm, the forward statistics of
memorization_check.py (median nearest-training distance, near-copy and ratio
test fractions), so the attraction towards training hits can be followed
along the occupancy scan.

Features and scales are those of memorization_check.py, without the endcap
plane-normal z.  One JSON summary is written per collection.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from memorization_check import (
    COLLECTIONS, NEAR_COPY_FRACTION, RATIO_THRESHOLD, evaluation_events,
    load_event, load_training_pool, nearest_in_sensor, within_sensor_scales,
)


FULL_BX_FILES_PER_POLARITY = 1666
COVERAGE_RADII = (0.1, 0.25, 0.5, 1.0)   # multiples of the median LOO distance
LEAK_TOLERANCE = 1e-4                    # scaled; float32 rounding is ~1e-6


def coverage(pool, pool_keys, hits, hit_keys, radii, workers=1):
    """Fraction of pool rows with a hit of the same sensor within each radius."""
    if not len(hits):
        return [0.0 for _ in radii]
    distance, _ = nearest_in_sensor(hits, hit_keys, pool, pool_keys, k=1, workers=workers)
    return [float(np.mean(distance[:, 0] < radius)) for radius in radii]


def forward_statistics(pool, pool_keys, hits, hit_keys, reference, workers=1):
    distance, _ = nearest_in_sensor(pool, pool_keys, hits, hit_keys, k=2,
                                    workers=workers)
    d1, d2 = distance[:, 0], distance[:, 1]
    matched = np.isfinite(d1)
    paired = matched & np.isfinite(d2) & (d2 > 0)
    return {
        "hits": int(len(hits)),
        "d1_median": float(np.median(d1[matched])) if np.any(matched) else None,
        "exact_match_fraction": float(np.mean(d1[matched] == 0)) if np.any(matched) else None,
        "float_copy_fraction": (float(np.mean(d1[matched] < LEAK_TOLERANCE))
                                if np.any(matched) else None),
        "near_copy_fraction": (float(np.mean(d1[matched] < NEAR_COPY_FRACTION * reference))
                               if np.any(matched) else None),
        "ratio_test_fraction": (float(np.mean(d1[paired] / d2[paired] < RATIO_THRESHOLD))
                                if np.any(paired) else None),
    }, d1


def summarize(rows):
    """Hit-weighted forward statistics and event-mean coverage of one arm."""
    hits = np.array([row["hits"] for row in rows], dtype=np.float64)
    out = {"events": len(rows), "mean_hits": float(hits.mean())}
    for key in ("d1_median", "exact_match_fraction", "float_copy_fraction",
                "near_copy_fraction",
                "ratio_test_fraction"):
        values = np.array([np.nan if row[key] is None else row[key] for row in rows])
        ok = np.isfinite(values)
        out[key] = float(np.average(values[ok], weights=hits[ok])) if np.any(ok) else None
    out["coverage"] = {
        f"{factor:g}": float(np.mean([row["coverage"][i] for row in rows]))
        for i, factor in enumerate(COVERAGE_RADII)
    }
    return out


def check_point(short, point, sim_hits, names, scaled_pool, pool_keys, scales,
                reference, radii, workers=1):
    sources = json.loads((Path(point) / "sources.json").read_text())
    files = int(sources["n_files_per_polarity"])
    arms = {"generated": [], "sim": [], "sim_unleaked": []}
    events = []
    for event in evaluation_events([point]):
        gen, gen_keys, sim, sim_keys, report = load_event(short, event, sim_hits, names)
        events.append(report)
        for name, hits, keys in (("generated", gen, gen_keys), ("sim", sim, sim_keys)):
            hits = hits / scales
            stats, d1 = forward_statistics(scaled_pool, pool_keys, hits, keys,
                                           reference, workers)
            stats["coverage"] = coverage(scaled_pool, pool_keys, hits, keys, radii, workers)
            stats["event_id"] = event["event_id"]
            arms[name].append(stats)
            if name == "sim":
                keep = ~(d1 < LEAK_TOLERANCE)
                clean, _ = forward_statistics(scaled_pool, pool_keys, hits[keep],
                                              keys[keep], reference, workers)
                clean["coverage"] = coverage(scaled_pool, pool_keys, hits[keep],
                                             keys[keep], radii, workers)
                clean["event_id"] = event["event_id"]
                arms["sim_unleaked"].append(clean)
        print(f"{short} {Path(point).name} {event['event_id']}: "
              f"gen {len(gen_keys):,} sim {len(sim_keys):,}", flush=True)
    summaries = {name: summarize(rows) for name, rows in arms.items()}
    gen, sim = summaries["generated"], summaries["sim_unleaked"]
    return {
        "point": str(Path(point).resolve()),
        "files_per_polarity": files,
        "bx_fraction": files / FULL_BX_FILES_PER_POLARITY,
        "event_hits_over_training_pool": gen["mean_hits"] / len(pool_keys),
        "generated_over_sim_unleaked_d1": (
            gen["d1_median"] / sim["d1_median"] if sim["d1_median"] else None),
        "generated_over_sim_unleaked_coverage": {
            radius: (gen["coverage"][radius] / sim["coverage"][radius]
                     if sim["coverage"][radius] else None)
            for radius in gen["coverage"]
        },
        "arms": summaries,
        "per_event": arms,
        "events": events,
    }


def check_collection(short, datasets, points, sim_hits, workers=1):
    """points and sim_hits are parallel lists: event IDs repeat across points."""
    names, pool, pool_keys, _, _ = load_training_pool(short, datasets)
    scales, degenerate = within_sensor_scales(pool, pool_keys, names=names)
    scaled_pool = pool / scales
    loo, _ = nearest_in_sensor(scaled_pool, pool_keys, scaled_pool, pool_keys, k=2,
                               workers=workers)
    reference = float(np.median(loo[np.isfinite(loo[:, 1]), 1]))
    radii = [factor * reference for factor in COVERAGE_RADII]
    results = [
        check_point(short, point, sim_dir, names, scaled_pool, pool_keys, scales,
                    reference, radii, workers)
        for point, sim_dir in zip(points, sim_hits)
    ]
    results.sort(key=lambda row: row["files_per_polarity"])
    return {
        "collection": short,
        "features": list(names),
        "feature_scales": dict(zip(names, (float(v) for v in scales))),
        "degenerate_features": degenerate,
        "training_pool_hits": int(len(pool_keys)),
        "training_loo_median_distance": reference,
        "coverage_radii_over_loo_median": list(COVERAGE_RADII),
        "points": results,
    }


def print_summary(output, radius="0.25"):
    print(f"coverage radius {radius} x LOO median; SIM arm excludes exact training rows")
    print(f"{'coll':5} {'BX%':>7} {'hits/pool':>9} {'gen/sim d1':>10} "
          f"{'cov gen':>8} {'cov sim':>8} {'gen/sim':>8} {'ratio gen/sim':>14} "
          f"{'SIM leak':>9}")
    reports = [json.loads(path.read_text()) for path in Path(output).glob("*.json")]
    for report in sorted(reports, key=lambda r: COLLECTIONS.index(r["collection"])):
        for row in report["points"]:
            gen, sim = row["arms"]["generated"], row["arms"]["sim_unleaked"]
            print(
                f"{report['collection']:5} {100 * row['bx_fraction']:7.2f} "
                f"{row['event_hits_over_training_pool']:9.3f} "
                f"{row['generated_over_sim_unleaked_d1']:10.3f} "
                f"{gen['coverage'][radius]:8.4f} {sim['coverage'][radius]:8.4f} "
                f"{row['generated_over_sim_unleaked_coverage'][radius]:8.3f} "
                f"{gen['ratio_test_fraction']:7.3f}{sim['ratio_test_fraction']:7.3f} "
                f"{row['arms']['sim']['float_copy_fraction']:9.4f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", choices=COLLECTIONS)
    parser.add_argument("--datasets", help="10%%-corpus datasets root")
    parser.add_argument("--point", action="append", default=[],
                        help="Occupancy point with sources.json, conditions, count_samples")
    parser.add_argument("--sim-hits", action="append", default=[],
                        help="extract_sim_hits.py directory of the matching --point")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, help="Directory of per-collection JSON")
    parser.add_argument("--summarize", action="store_true",
                        help="Print a table of existing per-collection JSON and exit")
    args = parser.parse_args()
    if args.summarize:
        print_summary(args.output)
        return
    if not (args.collection and args.datasets and args.point):
        parser.error("--collection, --datasets and --point are required")
    if len(args.sim_hits) != len(args.point):
        parser.error("give one --sim-hits directory per --point")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{args.collection}.json"
    if destination.exists():
        raise FileExistsError(f"refusing to replace {destination}")
    report = check_collection(args.collection, args.datasets, args.point,
                              args.sim_hits, args.workers)
    partial = destination.with_suffix(".json.partial")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(destination)


if __name__ == "__main__":
    main()
