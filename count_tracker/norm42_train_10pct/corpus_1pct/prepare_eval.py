#!/usr/bin/env python3
"""Plan the 1%-corpus COUNT arm on existing occupancy-extension points.

The plan has the occupancy_extension plan.json format and reuses the chosen
points' conditions, sources and SIM reconstructions (by default 0.6%, 1.0%
and 7.7% BX from priority2_existing_low), so only the COUNT arm is sampled
and reconstructed.  The SIM and 10%-model counts of the same events come from
the cached reports through replay_control/replay_report.py.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay_control"))
from prepare_replay import reuse_points  # noqa: E402


DEFAULT_TAGS = ("n0010", "n0017", "n0129")


def prepare(output, reuse_plan, tags=DEFAULT_TAGS, model_root=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to replace {output}")
    points = [p for p in reuse_points(reuse_plan) if p["tag"] in tags]
    missing = sorted(set(tags) - {p["tag"] for p in points})
    if missing:
        raise KeyError(f"tags not in {reuse_plan}: {missing}")
    for point in points:
        for name in ("conditions", "sources.json"):
            if not (Path(point["source_point"]) / name).exists():
                raise FileNotFoundError(Path(point["source_point"]) / name)
    output.mkdir(parents=True)
    for point in points:
        directory = output / point["tag"]
        directory.mkdir()
        source = Path(point["source_point"])
        (directory / "conditions").symlink_to(source / "conditions")
        (directory / "sources.json").symlink_to(source / "sources.json")
    plan = {
        "kind": "norm42_corpus_size_count_eval",
        "mode": "count_model",
        "model_root": None if model_root is None else str(Path(model_root).resolve()),
        "comparison": "COUNT arm of a new corpus-size model versus the existing paired SIM",
        "reuse_plans": [str(Path(reuse_plan).resolve())],
        "points": sorted(points, key=lambda point: point["files_per_polarity"]),
    }
    (output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reuse-plan", required=True)
    parser.add_argument("--tag", action="append", help=f"point tag (default {DEFAULT_TAGS})")
    parser.add_argument("--model-root")
    args = parser.parse_args()
    plan = prepare(args.output, args.reuse_plan, tuple(args.tag or DEFAULT_TAGS), args.model_root)
    for point in plan["points"]:
        print(f"{point['tag']:8} {100 * point['fraction_of_full_bx_reference']:7.3f}% "
              f"{len(point['events'])} events  {point['reconstruction']}")


if __name__ == "__main__":
    main()
