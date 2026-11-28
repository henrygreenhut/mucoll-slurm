#!/usr/bin/env python3
"""Replay versus SIM versus 10%-model COUNT track multiplicities.

occupancy_extension/report.py re-reads the SIM reconstructions, but the
reused scan_03 SIM reconstructions have since been cleaned from scratch.  The
SIM and 10%-model COUNT track counts of every event survive in the reports
of the occupancy-extension waves, so this report takes them from there and
reads only the replay reconstructions.  Both report formats are accepted:

- reuse waves (report.py): results[].paired[] with sim_tracks and
  count_10pct_tracks, the SIM point given by plan.points[].sim_source_point;
- fresh paired cohorts (report_scan.py): results[].paired[] with SIM.si_tracks
  and COUNT.si_tracks, the SIM point being <scan root>/<tag>.

An event found in more than one report must have identical counts.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "occupancy_extension"))
from report import event_tracks  # noqa: E402


def cached_counts(report_paths):
    """(SIM point, event_id) -> {"sim": tracks, "count_10pct": tracks}."""
    counts = {}

    def add(point, event_id, sim, count):
        key = (os.path.realpath(point), event_id)
        value = {"sim": sim, "count_10pct": count}
        if key in counts and counts[key] != value:
            raise ValueError(f"conflicting cached counts for {key}: {counts[key]} vs {value}")
        counts[key] = value

    for path in report_paths:
        path = Path(path)
        report = json.loads(path.read_text())
        if "plan" in report:
            points = {p["tag"]: p["sim_source_point"] for p in report["plan"]["points"]}
            for row in report["results"]:
                for event in row["paired"]:
                    add(points[row["tag"]], event["event_id"],
                        event["sim_tracks"], event["count_10pct_tracks"])
        else:
            for row in report["results"]:
                for event in row["paired"]:
                    add(path.parent / row["tag"], event["event_id"],
                        event["SIM"]["si_tracks"], event["COUNT"]["si_tracks"])
    return counts


def summary(values):
    return {
        "events": len(values),
        "mean": statistics.mean(values),
        "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def build(root, report_paths, arm="replay"):
    root = Path(root).resolve()
    plan = json.loads((root / "plan.json").read_text())
    counts = cached_counts(report_paths)
    results = []
    for point in plan["points"]:
        rows = []
        for event in point["events"]:
            key = (os.path.realpath(point["sim_source_point"]), event["event_id"])
            if key not in counts:
                raise KeyError(f"no cached SIM count for {key}")
            replay = event_tracks(root / point["tag"], event["event_id"], "COUNT",
                                  point["reconstruction"])
            rows.append({"event_id": event["event_id"], f"{arm}_tracks": replay,
                         "sim_tracks": counts[key]["sim"],
                         "count_10pct_tracks": counts[key]["count_10pct"]})
        arms = ("sim", arm, "count_10pct")
        totals = {name: sum(row[f"{name}_tracks"] for row in rows) for name in arms}
        results.append({
            "tag": point["tag"],
            "files_per_polarity": point["files_per_polarity"],
            "fraction_of_full_bx_reference": point["fraction_of_full_bx_reference"],
            "reconstruction": point["reconstruction"],
            **{name: summary([row[f"{name}_tracks"] for row in rows]) for name in arms},
            f"{arm}_over_sim": totals[arm] / totals["sim"],
            "count_10pct_over_sim": totals["count_10pct"] / totals["sim"],
            "paired": rows,
        })
    return {"kind": "norm42_10pct_training_pool_replay_report", "mode": plan["mode"], "arm": arm,
            "cached_reports": [str(Path(p).resolve()) for p in report_paths],
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="replay plan root")
    parser.add_argument("--cached-report", action="append", required=True,
                        help="occupancy-extension report.json holding SIM counts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--arm", default="replay", help="label of the plan's COUNT arm")
    args = parser.parse_args()
    arm = args.arm
    report = build(args.root, args.cached_report, arm)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    fields = ("tag", "bx_fraction", "events", "sim_mean_tracks", f"{arm}_mean_tracks",
              "count_10pct_mean_tracks", f"{arm}_over_sim", "count_10pct_over_sim")
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report["results"]:
            writer.writerow({
                "tag": row["tag"], "bx_fraction": row["fraction_of_full_bx_reference"],
                "events": row["sim"]["events"], "sim_mean_tracks": row["sim"]["mean"],
                f"{arm}_mean_tracks": row[arm]["mean"],
                "count_10pct_mean_tracks": row["count_10pct"]["mean"],
                f"{arm}_over_sim": row[f"{arm}_over_sim"],
                "count_10pct_over_sim": row["count_10pct_over_sim"],
            })
    print(f"{'tag':14} {'BX%':>7} {'ev':>3} {'SIM':>10} {arm:>10} {'COUNT10':>10} "
          f"{arm + '/SIM':>10} {'COUNT10/SIM':>11}")
    for row in report["results"]:
        print(f"{row['tag']:14} {100 * row['fraction_of_full_bx_reference']:7.3f} "
              f"{row['sim']['events']:3d} {row['sim']['mean']:10.1f} "
              f"{row[arm]['mean']:10.1f} {row['count_10pct']['mean']:10.1f} "
              f"{row[f'{arm}_over_sim']:10.3f} {row['count_10pct_over_sim']:11.3f}")


if __name__ == "__main__":
    main()
