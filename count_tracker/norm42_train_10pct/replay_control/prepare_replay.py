#!/usr/bin/env python3
"""Build a replay-control plan over existing occupancy-extension points.

The plan has the occupancy_extension plan.json format, so plan_task.py, the
downstream input/digitization/CKF wrappers and report.py run on it
unchanged.  Every replay point reuses the conditions, sources and SIM
reconstructions of an existing point:

- --reuse-plan: every point of an occupancy_extension reuse plan
  (priority2_existing_low, priority3_one_100pct, ...);
- --fresh-scan: the n0167 point of a fresh paired 10% cohort.  Its tag gets
  the cohort suffix (n0167_first5) because two cohorts share n0167.

Each replay point directory receives symlinks to the source conditions and
sources.json, so memorization_check.py and coverage_check.py also accept it.

--pool-data-root replaces the 10%-corpus training pool by every row of a
Norm42 data root (the full-corpus model's corpus): <output>/pool holds the
manifest to pass to replay_sampler.py as --datasets.
"""

import argparse
import json
from pathlib import Path


FULL_BX_FILES_PER_POLARITY = 1666


def reuse_points(plan_path):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    for point in plan["points"]:
        yield {
            **{key: point[key] for key in (
                "tag", "sim_source_point", "reconstruction", "files_per_polarity",
                "fraction_of_full_bx_reference", "events", "training_overlap")},
            "source_point": str(plan_path.parent / point["tag"]),
        }


def fresh_points(scan_root):
    scan_root = Path(scan_root).resolve()
    scan = json.loads((scan_root / "scan.json").read_text())
    overlap = scan_root / "source_overlap.json"
    suffix = scan["cohort"].rsplit("_", 1)[-1]
    for point in scan["points"]:
        source = scan_root / point["tag"]
        sources = json.loads((source / "sources.json").read_text())
        yield {
            "tag": f"{point['tag']}_{suffix}",
            "sim_source_point": str(source),
            "reconstruction": "five-region",
            "files_per_polarity": point["files_per_polarity"],
            "fraction_of_full_bx_reference": point["fraction_of_full_bx_reference"],
            "events": [{"event_id": e["event_id"], "split": e["split"]}
                       for e in sources["events"]],
            "training_overlap": {
                "kind": "training-source-disjoint selection (Norm42 sidecar caveat)",
                "source_overlap": str(overlap) if overlap.exists() else None,
            },
            "source_point": str(source),
        }


def prepare(output, mode, reuse_plans=(), fresh_scans=(), seed=12345, pool_data_root=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to replace {output}")
    points = [p for path in reuse_plans for p in reuse_points(path)]
    points += [p for path in fresh_scans for p in fresh_points(path)]
    tags = [point["tag"] for point in points]
    if len(set(tags)) != len(tags):
        raise ValueError(f"duplicate point tags: {tags}")
    points.sort(key=lambda point: point["files_per_polarity"])
    for point in points:
        source = Path(point["source_point"])
        for name in ("conditions", "sources.json"):
            if not (source / name).exists():
                raise FileNotFoundError(source / name)
    output.mkdir(parents=True)
    for point in points:
        directory = output / point["tag"]
        directory.mkdir()
        source = Path(point["source_point"])
        (directory / "conditions").symlink_to(source / "conditions")
        (directory / "sources.json").symlink_to(source / "sources.json")
    if pool_data_root is not None:
        (output / "pool").mkdir()
        (output / "pool" / "dataset_manifest.json").write_text(json.dumps({
            "data_root": str(Path(pool_data_root).resolve()), "pool": "all_rows"}, indent=2) + "\n")
    plan = {
        "kind": "norm42_10pct_training_pool_replay_plan",
        "pool": "10pct_training" if pool_data_root is None else str(Path(pool_data_root).resolve()),
        "mode": mode,
        "seed": seed,
        "comparison": "training-pool replay versus the existing paired SIM reconstructions",
        "reuse_plans": [str(Path(path).resolve()) for path in reuse_plans],
        "fresh_scans": [str(Path(path).resolve()) for path in fresh_scans],
        "points": points,
    }
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("exact", "jitter"), required=True)
    parser.add_argument("--reuse-plan", action="append", default=[])
    parser.add_argument("--fresh-scan", action="append", default=[])
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--pool-data-root", help="replay from every row of this data root")
    args = parser.parse_args()
    if not (args.reuse_plan or args.fresh_scan):
        parser.error("give at least one --reuse-plan or --fresh-scan")
    plan = prepare(args.output, args.mode, args.reuse_plan, args.fresh_scan, args.seed,
                   args.pool_data_root)
    for point in plan["points"]:
        print(f"{point['tag']:14} {100 * point['fraction_of_full_bx_reference']:7.3f}% "
              f"{len(point['events'])} events  {point['reconstruction']}")


if __name__ == "__main__":
    main()
