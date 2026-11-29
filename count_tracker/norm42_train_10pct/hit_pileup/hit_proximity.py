#!/usr/bin/env python3
"""Within-event, same-sensor hit proximity of SIM, COUNT and replay hits.

For every hit, the distance to the nearest other hit of the same event and
sensor (3D, mm) and the time difference to that neighbour.  If a model piles
hits onto its finite training pool, its close-pair fractions rise above
SIM's once lambda (event BX / pool BX) exceeds about one.

Two references at each occupancy point:

- sim: the event's own Geant4 hits, with their real clumping;
- sim_shuffled: per sensor, the same number of hits drawn without replacement
  from the other SIM events of the point (needs at least three events).
  These are real hits placed independently, with no reuse, which is what an
  ideal per-hit model without memorization would produce.
"""

import argparse
import json
from pathlib import Path
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memorization_check import (  # noqa: E402
    COLLECTIONS, FEATURES, generated_hits, nearest_in_sensor, raw_hits,
)


RADII_MM = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 1.0)
TIME_WINDOW_NS = 1.0
MIN_SHUFFLE_EVENTS = 3
POSITION = [FEATURES.index(name) for name in ("x", "y", "z")]
TIME = FEATURES.index("asinh_t")


def split(values):
    return values[:, POSITION], np.sinh(values[:, TIME])


def neighbour_stats(xyz, time, keys, workers=1):
    distance, index = nearest_in_sensor(xyz, keys, xyz, keys, k=2, workers=workers)
    d1, partner = distance[:, 1], index[:, 1]
    has = partner >= 0
    dt = np.full(len(d1), np.inf)
    dt[has] = np.abs(time[has] - time[partner[has]])
    in_time = dt < TIME_WINDOW_NS
    return {
        "hits": int(len(d1)),
        "lone_fraction": float(np.mean(~has)) if len(d1) else None,
        "median_mm": float(np.median(d1[has])) if has.any() else None,
        "exact_duplicate_fraction": float(np.mean(d1 == 0)) if len(d1) else None,
        "within_mm": {f"{r:g}": float(np.mean(d1 <= r)) for r in RADII_MM},
        "within_mm_and_time": {f"{r:g}": float(np.mean((d1 <= r) & in_time)) for r in RADII_MM},
    }


def shuffled(target_keys, other_values, other_keys, rng):
    """Same per-sensor counts as target_keys, drawn from the other events' hits."""
    need_keys, need = np.unique(target_keys, return_counts=True)
    order = rng.permutation(len(other_keys))
    order = order[np.argsort(other_keys[order], kind="stable")]
    sorted_keys = other_keys[order]
    starts = np.searchsorted(sorted_keys, sorted_keys, side="left")
    rank = np.arange(len(sorted_keys)) - starts
    slot = np.searchsorted(need_keys, sorted_keys)
    slot = np.minimum(slot, len(need_keys) - 1)
    wanted = np.where(need_keys[slot] == sorted_keys, need[slot], 0)
    keep = order[rank < wanted]
    return other_values[keep], other_keys[keep], int(len(target_keys) - len(keep))


def mean_stats(rows):
    rows = [row for row in rows if row["hits"]]
    if not rows:
        return None
    weights = np.array([row["hits"] for row in rows], dtype=float)
    def average(get):
        values = np.array([get(row) for row in rows], dtype=float)
        return float(np.sum(values * weights) / weights.sum())
    return {
        "events": len(rows),
        "hits_per_event": float(weights.mean()),
        "exact_duplicate_fraction": average(lambda r: r["exact_duplicate_fraction"]),
        "within_mm": {k: average(lambda r, k=k: r["within_mm"][k]) for k in rows[0]["within_mm"]},
        "within_mm_and_time": {k: average(lambda r, k=k: r["within_mm_and_time"][k])
                               for k in rows[0]["within_mm_and_time"]},
    }


def check_point(short, point, workers=1):
    sim = {}
    for event, path in point["sim_hits"].items():
        with np.load(path) as extracted:
            values, keys = raw_hits(extracted[short])
        sim[event] = (values, keys)
    arms = {"sim": {"events": {}}}
    for event, (values, keys) in sim.items():
        arms["sim"]["events"][event] = neighbour_stats(*split(values), keys, workers)
    if len(sim) >= MIN_SHUFFLE_EVENTS:
        arms["sim_shuffled"] = {"events": {}}
        for event, (values, keys) in sim.items():
            others = [sim[e] for e in sim if e != event]
            rng = np.random.default_rng(zlib.crc32(f"{point['label']}/{event}/{short}".encode()))
            drawn, drawn_keys, missing = shuffled(
                keys, np.concatenate([o[0] for o in others]),
                np.concatenate([o[1] for o in others]), rng)
            stats = neighbour_stats(*split(drawn), drawn_keys, workers)
            stats["unfilled_hits"] = missing
            arms["sim_shuffled"]["events"][event] = stats
    for arm, spec in point["arms"].items():
        arms[arm] = {"pool_bx": spec["pool_bx"], "lambda": spec["lambda"], "events": {}}
        for event, directory in spec["samples"].items():
            rows = np.load(Path(directory) / "test" / event / f"tabddpm_{short}_samples.npy")
            values, keys = generated_hits(rows)
            arms[arm]["events"][event] = neighbour_stats(*split(values), keys, workers)
    for arm in arms.values():
        arm["mean"] = mean_stats(list(arm["events"].values()))
        # Paired with the same events' SIM, the comparison that removes density.
        shared = [e for e in arm["events"] if e in arms["sim"]["events"]]
        arm["sim_same_events"] = mean_stats([arms["sim"]["events"][e] for e in shared])
    return {"label": point["label"], "bx": point["bx"], "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--collection", required=True, choices=COLLECTIONS)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    points = []
    for point in spec["points"]:
        print(f"{args.collection} {point['label']}", flush=True)
        points.append(check_point(args.collection, point, args.workers))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    partial.write_text(json.dumps({"collection": args.collection, "radii_mm": RADII_MM,
                                   "time_window_ns": TIME_WINDOW_NS, "points": points},
                                  indent=2) + "\n")
    partial.replace(args.output)


if __name__ == "__main__":
    main()
