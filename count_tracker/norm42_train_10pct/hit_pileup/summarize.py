#!/usr/bin/env python3
"""Tables of the pile-up study: hit proximity and per-track hit usage.

Proximity: per point and arm, the fraction of hits with a same-sensor
neighbour within each radius, divided by the same events' SIM fraction.
Tracks: per point and arm, means over events of the digitization and
reconstruction quantities, with arm/SIM ratios where SIM exists.
Layers and regions: per point, arm and detector layer (or theta region), the
fraction of available hits used by tracks, divided by the same events' SIM
or full-model fraction where those events exist.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics


PROXIMITY_RADII = ("0.01", "0.05", "0.25")
TRACK_FIELDS = (
    ("tracks", lambda r: r["reconstruction"]["tracks"]),
    ("hits_per_track", lambda r: r["reconstruction"]["hits_per_track_mean"]),
    ("used_fraction", lambda r: r["reconstruction"]["used_fraction"]),
    ("shared_hit_fraction", lambda r: r["reconstruction"]["shared_hit_fraction"]),
    ("available_hits", lambda r: r["reconstruction"]["available_hits"]),
    ("sim_hits", lambda r: r["digitization"]["total"]["sim_hits"]),
    ("digi_hits", lambda r: r["digitization"]["total"]["digi_hits"]),
    ("digi_over_sim", lambda r: r["digitization"]["total"]["digi_over_sim"]),
    ("sim_per_digi_max", lambda r: max(c["sim_per_digi_mean"] or 0
                                       for c in r["digitization"]["collections"].values())),
)


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def proximity_rows(proximity_dir):
    rows = []
    for path in sorted(Path(proximity_dir).glob("*.json")):
        report = json.loads(path.read_text())
        for point in report["points"]:
            for arm, data in point["arms"].items():
                if not data["mean"] or not data["sim_same_events"]:
                    continue
                row = {"collection": report["collection"], "point": point["label"],
                       "bx": point["bx"], "arm": arm, "lambda": data.get("lambda"),
                       "events": data["mean"]["events"],
                       "exact_duplicates": data["mean"]["exact_duplicate_fraction"]}
                for radius in PROXIMITY_RADII:
                    value = data["mean"]["within_mm_and_time"][radius]
                    reference = data["sim_same_events"]["within_mm_and_time"][radius]
                    row[f"within_{radius}mm"] = value
                    row[f"within_{radius}mm_over_sim"] = value / reference if reference else None
                rows.append(row)
    return rows


def distribution_rows(distribution_dir):
    rows = []
    for path in sorted(Path(distribution_dir).glob("*.json")):
        report = json.loads(path.read_text())
        for point in report["points"]:
            for arm, data in point["arms"].items():
                if not data["mean"]:
                    continue
                row = {"collection": report["collection"], "point": point["label"],
                       "bx": point["bx"], "arm": arm, "lambda": data.get("lambda"),
                       "events": data["mean"]["events"]}
                for group in ("global", "local", "spread"):
                    for name, value in data["mean"][group].items():
                        row[f"{group}_{name}"] = value
                rows.append(row)
    return rows


def track_rows(track_dir):
    grouped = {}
    for path in sorted(Path(track_dir).glob("*.json")):
        result = json.loads(path.read_text())
        grouped.setdefault((result["point"], result["bx"], result["arm"]), {})[result["event_id"]] = result
    rows = []
    for (point, bx, arm), events in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][2])):
        sim = grouped.get((point, bx, "sim"), {})
        row = {"point": point, "bx": bx, "arm": arm, "events": len(events),
               "paired_sim_events": len(set(events) & set(sim))}
        for name, get in TRACK_FIELDS:
            row[name] = mean(get(r) for r in events.values())
            paired = [e for e in events if e in sim]
            if arm != "sim" and paired:
                numerator = mean(get(events[e]) for e in paired)
                denominator = mean(get(sim[e]) for e in paired)
                row[f"{name}_over_sim"] = (numerator / denominator
                                           if numerator is not None and denominator else None)
        rows.append(row)
    return rows


BREAKDOWNS = {
    "layers": lambda r: {k: (v["available"], v["used"], None)
                         for k, v in r["reconstruction"]["layers"].items()},
    "regions": lambda r: {k: (v["available_hits"], v["unique_hits_used"], v["tracks"])
                          for k, v in r["reconstruction"]["regions"].items()},
}
REFERENCES = ("sim", "count_full")


def breakdown_rows(track_dir, kind):
    """Used fraction per layer or region, pooled over events, with paired ratios."""
    grouped = {}
    for path in sorted(Path(track_dir).glob("*.json")):
        result = json.loads(path.read_text())
        if "layers" not in result["reconstruction"]:
            continue
        grouped.setdefault((result["point"], result["bx"], result["arm"]), {})[
            result["event_id"]] = BREAKDOWNS[kind](result)

    def pooled(events, key):
        parts = [events[e][key] for e in events if key in events[e]]
        available = sum(p[0] for p in parts)
        tracks = [p[2] for p in parts if p[2] is not None]
        return {"available": available, "used": sum(p[1] for p in parts),
                "used_fraction": sum(p[1] for p in parts) / available if available else None,
                "tracks": sum(tracks) if tracks else None}

    rows = []
    for (point, bx, arm), events in sorted(grouped.items(), key=lambda item: (item[0][1], item[0][2])):
        for key in sorted({k for parts in events.values() for k in parts}):
            row = {"point": point, "bx": bx, "arm": arm, kind[:-1]: key, "events": len(events),
                   **pooled(events, key)}
            for reference in REFERENCES:
                other = grouped.get((point, bx, reference), {})
                paired = sorted(set(events) & set(other))
                if arm == reference or not paired:
                    continue
                mine = pooled({e: events[e] for e in paired}, key)
                theirs = pooled({e: other[e] for e in paired}, key)
                for name in ("used_fraction", "tracks"):
                    if mine[name] is not None and theirs[name]:
                        row[f"{name}_over_{reference}"] = mine[name] / theirs[name]
                row[f"paired_{reference}_events"] = len(paired)
            rows.append(row)
    return rows


def write_csv(path, rows):
    fields = []
    for row in rows:
        fields += [key for key in row if key not in fields]
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def show(rows, columns):
    print("  ".join(f"{c:>14}" for c in columns))
    for row in rows:
        cells = []
        for column in columns:
            value = row.get(column)
            cells.append(f"{value:14.4g}" if isinstance(value, float) else f"{str(value):>14}")
        print("  ".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proximity-dir", type=Path)
    parser.add_argument("--track-dir", type=Path)
    parser.add_argument("--distribution-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.proximity_dir:
        rows = proximity_rows(args.proximity_dir)
        write_csv(args.output_dir / "proximity_summary.csv", rows)
        show(rows, ["collection", "point", "arm", "lambda", "events", "exact_duplicates"]
             + [f"within_{r}mm_over_sim" for r in PROXIMITY_RADII])
    if args.distribution_dir:
        rows = distribution_rows(args.distribution_dir)
        write_csv(args.output_dir / "distribution_summary.csv", rows)
        show(rows, ["collection", "point", "arm", "events", "global_logE", "global_asinh_t",
                    "local_logE", "local_asinh_t", "local_x", "spread_x", "spread_asinh_t"])
    if args.track_dir:
        rows = track_rows(args.track_dir)
        write_csv(args.output_dir / "track_summary.csv", rows)
        show(rows, ["point", "arm", "events", "tracks", "tracks_over_sim", "hits_per_track",
                    "hits_per_track_over_sim", "used_fraction", "shared_hit_fraction",
                    "digi_hits_over_sim", "digi_over_sim"])
        for kind in BREAKDOWNS:
            write_csv(args.output_dir / f"{kind}_summary.csv", breakdown_rows(args.track_dir, kind))


if __name__ == "__main__":
    main()
