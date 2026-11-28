#!/usr/bin/env python3
"""Nearest-neighbour memorization check for the 10%-corpus COUNT model.

A hit-level model that memorizes its training set replays near-copies of
training hits.  For every query hit this program finds the nearest
training-pool hit in the same sensor (side, layer, module, sensor) and
compares three query arms:

- generated: COUNT hits of the evaluation events;
- sim: the SIM hits of those same events, extracted from their ROOT sources by
  extract_sim_hits.py.  They have the generated arm's per-sensor counts by
  construction, so the two arms are matched sensor by sensor.  SIM hits that
  exactly reproduce a training row measure train/evaluation leakage by
  content; the Norm42 source-ID sidecar is not row-aligned with the raw hit
  arrays and is not used;
- validation: the row-level held-out rows of the training corpus.  They share
  source files (and therefore particles) with the training pool, so they show
  how close correlated real data sit, not an independent reference.

If generated hits sit much closer to the training pool than fresh SIM hits,
the model replays its training data.  The within-event near-duplicate
fraction, the fraction of an event's hits with another hit of the same event
and sensor closer than the near-copy threshold, measures the duplication that
replay produces.  (Sharing a nearest training hit is not a replay signature:
fresh data matched to a pool of similar size share neighbours just as often.)

Distances use logE, asinh(t / 1 ns), x, y, z, each divided by the median
within-sensor robust spread of that feature in the training pool.  Endcap z
is the sensor-plane normal: its within-sensor spread is only the silicon
depth (microns), so dividing by it lets any small off-plane offset dominate
the distance.  It is dropped for the endcap collections.  The
program reads only its inputs and writes one JSON summary per collection.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


COLLECTIONS = ("VBC", "VEC", "ITBC", "ITEC", "OTBC", "OTEC")
FEATURES = ("logE", "asinh_t", "x", "y", "z")
PLANE_NORMAL_FEATURE = {"VEC": "z", "ITEC": "z", "OTEC": "z"}
MIN_SCALE_HITS = 8           # sensors with fewer training hits do not set scales
NEAR_COPY_FRACTION = 0.1      # near copy: d1 < 0.1 x median training LOO distance
RATIO_THRESHOLD = 1 / 3       # Carlini et al. style d1 / d2 test
QUANTILES = (10, 25, 50, 75, 90)


def sensor_keys(side, layer, module, sensor):
    """Pack integer sensor coordinates into one int64 key per hit."""
    side, layer, module, sensor = (
        np.rint(np.asarray(value, dtype=np.float64)).astype(np.int64)
        for value in (side, layer, module, sensor)
    )
    if (np.any(np.abs(side) >= 128) or np.any((layer < 0) | (layer >= 256))
            or np.any((module < 0) | (module >= 1 << 20))
            or np.any((sensor < 0) | (sensor >= 1 << 16))):
        raise ValueError("sensor coordinate outside the packed key range")
    return ((side + 128) << 44) | (layer << 36) | (module << 16) | sensor


def feature_rows(log_e, time, x, y, z):
    return np.column_stack([log_e, np.arcsinh(time), x, y, z]).astype(np.float64)


def collection_features(short):
    """Feature names used for one collection, without its plane normal."""
    return tuple(name for name in FEATURES if name != PLANE_NORMAL_FEATURE.get(short))


def select_features(values, names):
    return values[:, [FEATURES.index(name) for name in names]]


def raw_hits(rows):
    """Raw Norm42 rows: Edep, x, y, z, t, system, side, layer, module, sensor."""
    rows = np.asarray(rows, dtype=np.float64)
    if np.any(rows[:, 0] <= 0):
        raise ValueError("energy deposition must be positive before log transform")
    return (
        feature_rows(np.log(rows[:, 0]), rows[:, 4], rows[:, 1], rows[:, 2], rows[:, 3]),
        sensor_keys(rows[:, 6], rows[:, 7], rows[:, 8], rows[:, 9]),
    )


def generated_hits(rows):
    """Sampler rows: logE, time, r, phi, z, side, layer, module, sensor."""
    rows = np.asarray(rows, dtype=np.float64)
    r, phi = rows[:, 2], rows[:, 3]
    return (
        feature_rows(rows[:, 0], rows[:, 1], r * np.cos(phi), r * np.sin(phi), rows[:, 4]),
        sensor_keys(rows[:, 5], rows[:, 6], rows[:, 7], rows[:, 8]),
    )


def condition_keys(rows):
    """Condition rows: system, side, layer, module, sensor."""
    rows = np.asarray(rows)
    return sensor_keys(rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4])


def within_sensor_scales(values, keys, min_hits=MIN_SCALE_HITS, names=FEATURES):
    """Median over sensors of each feature's within-sensor IQR / 1.349.

    A feature with no within-sensor spread (for example a sensor-plane
    coordinate) keeps unit scale and is reported as degenerate.
    """
    scales, degenerate = [], []
    for name, column in zip(names, values.T):
        order = np.lexsort((column, keys))
        sorted_keys, sorted_values = keys[order], column[order]
        starts = np.flatnonzero(np.r_[True, sorted_keys[1:] != sorted_keys[:-1]])
        counts = np.diff(np.r_[starts, len(sorted_keys)])
        use = counts >= min_hits
        first, size = starts[use], counts[use]
        q25 = sorted_values[first + np.floor(0.25 * (size - 1)).astype(np.int64)]
        q75 = sorted_values[first + np.floor(0.75 * (size - 1)).astype(np.int64)]
        spread = (q75 - q25) / 1.349
        spread = spread[spread > 0]
        if len(spread):
            scales.append(float(np.median(spread)))
        else:
            scales.append(1.0)
            degenerate.append(name)
    return np.asarray(scales), degenerate


def nearest_in_sensor(pool, pool_keys, query, query_keys, k, workers=1):
    """The k nearest pool rows of each query row within the same sensor.

    Missing neighbours (a sensor with fewer than k pool rows, or none) have
    distance inf and index -1.
    """
    distance = np.full((len(query), k), np.inf)
    index = np.full((len(query), k), -1, dtype=np.int64)
    pool_order = np.argsort(pool_keys, kind="stable")
    sorted_pool_keys = pool_keys[pool_order]
    query_order = np.argsort(query_keys, kind="stable")
    sorted_query_keys = query_keys[query_order]
    starts = np.flatnonzero(np.r_[True, sorted_query_keys[1:] != sorted_query_keys[:-1]])
    ends = np.r_[starts[1:], len(sorted_query_keys)]
    for start, end in zip(starts, ends):
        key = sorted_query_keys[start]
        lo = np.searchsorted(sorted_pool_keys, key, side="left")
        hi = np.searchsorted(sorted_pool_keys, key, side="right")
        if lo == hi:
            continue
        rows, queries = pool_order[lo:hi], query_order[start:end]
        kk = min(k, hi - lo)
        d, i = cKDTree(pool[rows]).query(query[queries], k=kk, workers=workers)
        distance[queries, :kk] = np.reshape(d, (len(queries), kk))
        index[queries, :kk] = rows[np.reshape(i, (len(queries), kk))]
    return distance, index


def within_event_neighbour_distance(values, keys, event_codes, workers=1):
    """Distance from each hit to its nearest other hit of the same event and sensor."""
    if len(event_codes) and int(event_codes.max()) >= 1 << 11:
        raise ValueError("too many events for the packed event-sensor key")
    event_keys = keys | (event_codes.astype(np.int64) << 52)
    distance, _ = nearest_in_sensor(values, event_keys, values, event_keys, k=2,
                                    workers=workers)
    return distance[:, 1]


def summarize_arm(d1, d2, delta, scale_reference, self_distance=None, names=FEATURES):
    matched = np.isfinite(d1)
    near = d1[matched]
    paired = matched & np.isfinite(d2) & (d2 > 0)
    summary = {
        "queries": int(len(d1)),
        "unmatched_sensor": int(np.count_nonzero(~matched)),
        "d1_quantiles": {
            f"q{q}": float(np.percentile(near, q)) for q in QUANTILES
        } if len(near) else None,
        "exact_match_fraction": float(np.mean(near == 0)) if len(near) else None,
        "d1_median_over_training_loo_median": (
            float(np.median(near) / scale_reference) if len(near) else None),
        "near_copy_fraction": (
            float(np.mean(near < NEAR_COPY_FRACTION * scale_reference))
            if len(near) else None),
        "ratio_test_fraction": (
            float(np.mean(d1[paired] / d2[paired] < RATIO_THRESHOLD))
            if np.any(paired) else None),
        "median_abs_feature_delta": dict(zip(
            names, (float(v) for v in np.median(np.abs(delta[matched]), axis=0))
        )) if len(near) else None,
    }
    if self_distance is not None:
        paired = np.isfinite(self_distance)
        summary["within_event_neighbour_median"] = (
            float(np.median(self_distance[paired])) if np.any(paired) else None)
        summary["within_event_near_duplicate_fraction"] = float(np.mean(
            self_distance < NEAR_COPY_FRACTION * scale_reference))
    return summary


def evaluation_events(points, max_events=None):
    events = []
    for point in points:
        point = Path(point).resolve()
        manifest = json.loads((point / "sources.json").read_text())
        for event in manifest["events"]:
            events.append({
                "point": point,
                "event_id": event["event_id"],
                "split": event["split"],
            })
    return events[:max_events] if max_events else events


def key_count_difference(keys, reference_keys):
    """Sum over sensors of |count(keys) - count(reference_keys)|."""
    values = np.unique(np.r_[keys, reference_keys])
    left = np.bincount(np.searchsorted(values, keys), minlength=len(values))
    right = np.bincount(np.searchsorted(values, reference_keys), minlength=len(values))
    return int(np.abs(left - right).sum())


def load_training_pool(short, datasets):
    """Feature names and unscaled training-pool and validation hits."""
    datasets = Path(datasets).resolve()
    dataset_manifest = json.loads((datasets / "dataset_manifest.json").read_text())
    data = np.load(Path(dataset_manifest["data_root"]) / f"{short}_data.npy", mmap_mode="r")
    provenance = datasets / short / "provenance"
    train_rows = np.sort(np.load(provenance / "train_full_row_index.npy"))
    val_rows = np.sort(np.load(provenance / "val_full_row_index.npy"))
    names = collection_features(short)
    pool, pool_keys = raw_hits(data[train_rows])
    val, val_keys = raw_hits(data[val_rows])
    return names, select_features(pool, names), pool_keys, select_features(val, names), val_keys


def load_event(short, event, sim_hits, names):
    """Generated and SIM hits of one evaluation event, plus a count report."""
    base = event["point"]
    gen_path = (base / "count_samples" / event["split"] / event["event_id"]
                / f"tabddpm_{short}_samples.npy")
    cond_path = (base / "conditions" / event["split"] / event["event_id"]
                 / f"{short}_conditions.npy")
    gen, gen_keys = generated_hits(np.load(gen_path))
    requested_keys = condition_keys(np.load(cond_path))
    with np.load(Path(sim_hits) / f"{event['event_id']}.npz") as extracted:
        sim, sim_keys = raw_hits(extracted[short])
    report = {
        "event_id": event["event_id"],
        "point": str(base),
        "requested_hits": int(len(requested_keys)),
        "generated_hits": int(len(gen_keys)),
        "sim_hits": int(len(sim_keys)),
        "sim_vs_requested_sensor_count_difference": key_count_difference(
            sim_keys, requested_keys),
    }
    return (select_features(gen, names), gen_keys,
            select_features(sim, names), sim_keys, report)


def check_collection(short, datasets, points, sim_hits, max_events=None, workers=1):
    names, pool, pool_keys, val, val_keys = load_training_pool(short, datasets)

    events = evaluation_events(points, max_events)
    gen_parts, sim_parts, event_reports = [], [], []
    for code, event in enumerate(events):
        gen, gen_keys, sim, sim_keys, report = load_event(short, event, sim_hits, names)
        event_reports.append(report)
        gen_parts.append((gen, gen_keys, np.full(len(gen_keys), code)))
        sim_parts.append((sim, sim_keys, np.full(len(sim_keys), code)))

    gen, gen_keys, gen_codes = (np.concatenate(v) for v in zip(*gen_parts))
    sim, sim_keys, sim_codes = (np.concatenate(v) for v in zip(*sim_parts))

    scales, degenerate = within_sensor_scales(pool, pool_keys, names=names)
    arms = {"training_pool": pool, "validation": val, "generated": gen, "sim": sim}
    arm_keys = {"training_pool": pool_keys, "validation": val_keys,
                "generated": gen_keys, "sim": sim_keys}
    bounds = np.cumsum([0] + [len(v) for v in arms.values()])
    query = np.concatenate([v / scales for v in arms.values()])
    query_keys = np.concatenate(list(arm_keys.values()))
    scaled_pool = pool / scales
    distance, index = nearest_in_sensor(
        scaled_pool, pool_keys, query, query_keys, k=3, workers=workers)

    def arm(name):
        position = list(arms).index(name)
        return slice(bounds[position], bounds[position + 1])

    # The training pool finds itself at distance zero; its leave-one-out
    # neighbours are columns 1 and 2.
    loo = arm("training_pool")
    loo_d1, loo_d2, loo_index = distance[loo, 1], distance[loo, 2], index[loo, 1]
    loo_matched = np.isfinite(loo_d1)
    scale_reference = float(np.median(loo_d1[loo_matched]))

    def delta(rows, nearest):
        values = query[rows]
        out = np.full(values.shape, np.nan)
        ok = nearest >= 0
        out[ok] = values[ok] - scaled_pool[nearest[ok]]
        return out

    summaries = {
        "training_pool_leave_one_out": summarize_arm(
            loo_d1, loo_d2, delta(loo, loo_index), scale_reference, names=names),
        "validation": summarize_arm(
            distance[arm("validation"), 0], distance[arm("validation"), 1],
            delta(arm("validation"), index[arm("validation"), 0]), scale_reference,
            names=names),
    }
    for name, codes in (("generated", gen_codes), ("sim", sim_codes)):
        rows = arm(name)
        summaries[name] = summarize_arm(
            distance[rows, 0], distance[rows, 1],
            delta(rows, index[rows, 0]), scale_reference,
            self_distance=within_event_neighbour_distance(
                query[rows], arm_keys[name], codes, workers), names=names)

    gen_median = summaries["generated"]["d1_quantiles"]["q50"]
    sim_median = summaries["sim"]["d1_quantiles"]["q50"]
    return {
        "collection": short,
        "features": list(names),
        "feature_scales": dict(zip(names, (float(v) for v in scales))),
        "degenerate_features": degenerate,
        "training_loo_median_distance": scale_reference,
        "near_copy_threshold": NEAR_COPY_FRACTION * scale_reference,
        "ratio_threshold": RATIO_THRESHOLD,
        "training_pool_hits": int(len(pool)),
        "training_pool_sensors": int(len(np.unique(pool_keys))),
        "events": event_reports,
        "generated_over_sim_median_d1": (
            gen_median / sim_median if sim_median else None),
        "arms": summaries,
    }


def print_summary(output):
    rows = [json.loads(path.read_text()) for path in sorted(Path(output).glob("*.json"))]
    header = (f"{'coll':5} {'gen/sim d1':>10} {'near-copy gen/sim/val':>24} "
              f"{'ratio gen/sim':>14} {'in-event dup gen/sim':>21} {'SIM leak':>9}")
    print(header)
    for report in sorted(rows, key=lambda r: COLLECTIONS.index(r["collection"])):
        arms = report["arms"]
        print(
            f"{report['collection']:5} {report['generated_over_sim_median_d1']:10.3f} "
            f"{arms['generated']['near_copy_fraction']:8.3f}"
            f"{arms['sim']['near_copy_fraction']:8.3f}"
            f"{arms['validation']['near_copy_fraction']:8.3f} "
            f"{arms['generated']['ratio_test_fraction']:7.3f}"
            f"{arms['sim']['ratio_test_fraction']:7.3f} "
            f"{arms['generated']['within_event_near_duplicate_fraction']:10.3f}"
            f"{arms['sim']['within_event_near_duplicate_fraction']:10.3f} "
            f"{arms['sim']['exact_match_fraction']:9.4f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", choices=COLLECTIONS)
    parser.add_argument("--datasets", help="10%%-corpus datasets root")
    parser.add_argument("--point", action="append", default=[],
                        help="Evaluation point with sources.json, conditions, count_samples")
    parser.add_argument("--sim-hits", help="Directory of extract_sim_hits.py <event_id>.npz")
    parser.add_argument("--max-events", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", required=True, help="Directory of per-collection JSON")
    parser.add_argument("--summarize", action="store_true",
                        help="Print a table of existing per-collection JSON and exit")
    args = parser.parse_args()
    if args.summarize:
        print_summary(args.output)
        return
    if not (args.collection and args.datasets and args.point and args.sim_hits):
        parser.error("--collection, --datasets, --point and --sim-hits are required")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{args.collection}.json"
    if destination.exists():
        raise FileExistsError(f"refusing to replace {destination}")
    report = check_collection(
        args.collection, args.datasets, args.point, args.sim_hits,
        args.max_events, args.workers)
    partial = destination.with_suffix(".json.partial")
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(destination)
    print(json.dumps({
        "collection": report["collection"],
        "generated_over_sim_median_d1": report["generated_over_sim_median_d1"],
        "near_copy": {name: report["arms"][name]["near_copy_fraction"]
                      for name in ("generated", "sim", "validation")},
        "within_event_near_duplicates": {
            name: report["arms"][name]["within_event_near_duplicate_fraction"]
            for name in ("generated", "sim")},
    }, indent=2))


if __name__ == "__main__":
    main()
