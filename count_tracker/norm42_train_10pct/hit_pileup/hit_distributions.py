#!/usr/bin/env python3
"""Single-hit distributions of COUNT and replay hits against the same events' SIM.

The question: does a model trained on less data learn a blurrier per-sensor
distribution?  Per arm and event, against that event's own SIM hits:

- global: 1D Wasserstein distance of logE and asinh(t) over the collection,
  in units of the SIM standard deviation;
- local: per sensor with at least MIN_HITS hits in both, the 1D Wasserstein
  distance of each feature (logE, asinh_t and the in-plane positions), in
  units of the point's median within-sensor SIM spread, averaged over
  sensors weighted by the smaller hit count;
- spread: per sensor, the arm's standard deviation of each feature over
  SIM's; the median over sensors (above one: broader than SIM).

sim_shuffled (real hits of the point's other events, same per-sensor counts)
sets the floor: the distance between two independent sets of real hits.
"""

import argparse
import json
from pathlib import Path
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from hit_proximity import MIN_SHUFFLE_EVENTS, shuffled  # noqa: E402
from memorization_check import (  # noqa: E402
    COLLECTIONS, FEATURES, collection_features, generated_hits, raw_hits,
    select_features, within_sensor_scales,
)


MIN_HITS = 8
LOCAL_PROBS = (np.arange(16) + 0.5) / 16
GLOBAL_PROBS = (np.arange(512) + 0.5) / 512
GLOBAL_FEATURES = ("logE", "asinh_t")


def wasserstein(a, b, probs=GLOBAL_PROBS):
    """1D Wasserstein-1 distance from matched quantiles."""
    if not len(a) or not len(b):
        return None
    return float(np.mean(np.abs(np.quantile(a, probs) - np.quantile(b, probs))))


def sensor_groups(keys, sensors):
    """Sort order, group starts and counts of the given sensors in keys."""
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.searchsorted(sorted_keys, sensors, side="left")
    counts = np.searchsorted(sorted_keys, sensors, side="right") - starts
    return order, starts, counts


def sensor_quantiles(column, keys, starts, counts, probs=LOCAL_PROBS):
    """(sensors, probs) lower quantiles of column within each sensor.

    Sorting by (key, value) keeps the group starts of a sort by key alone.
    """
    values = column[np.lexsort((column, keys))]
    index = starts[:, None] + np.floor(probs[None, :] * (counts[:, None] - 1)).astype(np.int64)
    return values[index]


def sensor_std(column, order, starts, counts):
    values = column[order]
    sums = np.add.reduceat(values, starts) if len(starts) else np.zeros(0)
    squares = np.add.reduceat(values ** 2, starts) if len(starts) else np.zeros(0)
    mean = sums / counts
    return np.sqrt(np.maximum(squares / counts - mean ** 2, 0.0))


def compare(values, keys, sim_values, sim_keys, names, scales):
    """Global, local and spread metrics of one arm event against its SIM event."""
    result = {"hits": int(len(keys)), "global": {}, "local": {}, "spread": {}}
    for name in GLOBAL_FEATURES:
        column = FEATURES.index(name)
        width = float(np.std(sim_values[:, column]))
        distance = wasserstein(values[:, column], sim_values[:, column])
        result["global"][name] = distance / width if distance is not None and width else None
    arm_sensors, arm_counts = np.unique(keys, return_counts=True)
    sim_sensors, sim_counts = np.unique(sim_keys, return_counts=True)
    common, arm_at, sim_at = np.intersect1d(arm_sensors, sim_sensors, return_indices=True)
    use = (arm_counts[arm_at] >= MIN_HITS) & (sim_counts[sim_at] >= MIN_HITS)
    sensors = common[use]
    result["sensors"] = int(len(sensors))
    if not len(sensors):
        return result
    arm_groups = sensor_groups(keys, sensors)
    sim_groups = sensor_groups(sim_keys, sensors)
    weights = np.minimum(arm_groups[2], sim_groups[2]).astype(float)
    for name, scale in zip(names, scales):
        column = FEATURES.index(name)
        arm_q = sensor_quantiles(values[:, column], keys, *arm_groups[1:])
        sim_q = sensor_quantiles(sim_values[:, column], sim_keys, *sim_groups[1:])
        distance = np.mean(np.abs(arm_q - sim_q), axis=1) / scale
        result["local"][name] = float(np.sum(distance * weights) / weights.sum())
        arm_std = sensor_std(values[:, column], *arm_groups)
        sim_std = sensor_std(sim_values[:, column], *sim_groups)
        ok = sim_std > 0
        result["spread"][name] = float(np.median(arm_std[ok] / sim_std[ok])) if ok.any() else None
    return result


def mean_metrics(rows):
    rows = [row for row in rows if row.get("sensors")]
    if not rows:
        return None
    out = {"events": len(rows)}
    for group in ("global", "local", "spread"):
        out[group] = {}
        for name in rows[0][group]:
            values = [row[group][name] for row in rows if row[group].get(name) is not None]
            out[group][name] = float(np.mean(values)) if values else None
    return out


def check_point(short, point):
    names = collection_features(short)
    sim = {}
    for event, path in point["sim_hits"].items():
        with np.load(path) as extracted:
            sim[event] = raw_hits(extracted[short])
    pooled = np.concatenate([v for v, _ in sim.values()])
    pooled_keys = np.concatenate([k for _, k in sim.values()])
    scales, degenerate = within_sensor_scales(select_features(pooled, names), pooled_keys, names=names)
    arms = {}
    if len(sim) >= MIN_SHUFFLE_EVENTS:
        arms["sim_shuffled"] = {"events": {}}
        for event, (values, keys) in sim.items():
            others = [sim[e] for e in sim if e != event]
            rng = np.random.default_rng(zlib.crc32(f"{point['label']}/{event}/{short}".encode()))
            drawn, drawn_keys, _ = shuffled(keys, np.concatenate([o[0] for o in others]),
                                            np.concatenate([o[1] for o in others]), rng)
            arms["sim_shuffled"]["events"][event] = compare(
                drawn, drawn_keys, values, keys, names, scales)
    for arm, spec in point["arms"].items():
        arms[arm] = {"pool_bx": spec["pool_bx"], "lambda": spec["lambda"], "events": {}}
        for event, directory in spec["samples"].items():
            rows = np.load(Path(directory) / "test" / event / f"tabddpm_{short}_samples.npy")
            values, keys = generated_hits(rows)
            arms[arm]["events"][event] = compare(values, keys, *sim[event], names, scales)
    for arm in arms.values():
        arm["mean"] = mean_metrics(list(arm["events"].values()))
    return {"label": point["label"], "bx": point["bx"], "features": list(names),
            "within_sensor_scales": dict(zip(names, map(float, scales))),
            "degenerate": degenerate, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path, help="spec_proximity.json")
    parser.add_argument("--collection", required=True, choices=COLLECTIONS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    points = []
    for point in spec["points"]:
        print(f"{args.collection} {point['label']}", flush=True)
        points.append(check_point(args.collection, point))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    partial.write_text(json.dumps({"collection": args.collection, "min_hits": MIN_HITS,
                                   "points": points}, indent=2) + "\n")
    partial.replace(args.output)


if __name__ == "__main__":
    main()
