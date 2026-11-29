#!/usr/bin/env python3
"""No-ML replay control for the 10%-corpus COUNT model.

Writes COUNT-format samples without a model: every condition row (one
requested hit in one sensor) is filled with a training-pool hit drawn
uniformly from the same sensor.  The pool is exactly the 10%-corpus model's
training pool, so this is the sampler of a model that has memorized its
training data perfectly.  Running it through the unchanged input,
digitization and CKF chain shows how much of the COUNT/SIM track ratio
versus occupancy follows from corpus size alone.

Two modes:

- exact: training hits are copied unchanged;
- jitter: logE and asinh(t) of each copied hit get Gaussian noise whose
  width reproduces the generated arm's median distance to its nearest
  training hit in memorization_check.py (median |N(0, s)| = 0.6745 s).  The
  position moves towards one of its NEIGHBOURS nearest training hits in the
  same sensor, by a distance |N(0, 1)| times the quadrature sum of the
  position widths, at most the whole way.  A point between two hits of a
  flat sensor stays on that sensor; independent Gaussian noise in x, y, z
  instead leaves the sensor plane or crosses its edges, and CellID
  assignment then drops the hit (a third of VBC hits), while COUNT hits stay
  on their conditioning sensor.  Hits alone in their sensor keep their
  training position.

Rows use the sampler layout (logE, t, r, phi, z, side, layer, module,
sensor).  Condition rows whose sensor has no training hit are left unfilled
and written to tabddpm_<collection>_unfilled_conditions.npy, as the COUNT
sampler does under its drop policy.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memorization_check import (  # noqa: E402
    COLLECTIONS, condition_keys, nearest_in_sensor, sensor_keys,
)


MODES = ("exact", "jitter")
BARRELS = {"VBC", "ITBC", "OTBC"}
MEDIAN_ABS_NORMAL = 0.6744897501960817
NEIGHBOURS = 5


def jitter_widths(report):
    """Raw-unit Gaussian widths reproducing the generated median feature deltas."""
    scales = report["feature_scales"]
    deltas = report["arms"]["generated"]["median_abs_feature_delta"]
    return {name: scales[name] * deltas[name] / MEDIAN_ABS_NORMAL for name in deltas}


class TrainingPool:
    """Raw training rows sorted by sensor, with same-sensor nearest neighbours."""

    def __init__(self, rows, neighbours=0):
        rows = np.asarray(rows, dtype=np.float64)
        keys = sensor_keys(rows[:, 6], rows[:, 7], rows[:, 8], rows[:, 9])
        order = np.argsort(keys, kind="stable")
        self.rows, self.keys = rows[order], keys[order]
        self.neighbours = None
        if neighbours:
            # Column 0 is the row itself; missing neighbours are -1.
            position = self.rows[:, 1:4]
            _, index = nearest_in_sensor(position, self.keys, position, self.keys,
                                         k=neighbours + 1)
            self.neighbours = index[:, 1:]

    def draw(self, keys, rng):
        """Indices of one uniformly drawn pool row per key; -1 for empty sensors."""
        lo = np.searchsorted(self.keys, keys, side="left")
        hi = np.searchsorted(self.keys, keys, side="right")
        pick = np.full(len(keys), -1, dtype=np.int64)
        filled = hi > lo
        pick[filled] = lo[filled] + np.floor(
            rng.random(np.count_nonzero(filled)) * (hi - lo)[filled]).astype(np.int64)
        return pick


def jitter_positions(pool, pick, rng, widths, barrel):
    """Positions moved towards a random same-sensor neighbour of each picked row."""
    source = pool.rows[pick, 1:4]
    partners = pool.neighbours[pick, rng.integers(pool.neighbours.shape[1], size=len(pick))]
    alone = partners < 0
    if np.any(alone):
        # Fall back to any existing neighbour before keeping the hit in place.
        candidates = pool.neighbours[pick[alone]]
        first = np.where(candidates >= 0, candidates, np.iinfo(np.int64).max).min(axis=1)
        partners[alone] = np.where(first == np.iinfo(np.int64).max, -1, first)
    moved = partners >= 0
    direction = pool.rows[partners[moved], 1:4] - source[moved]
    length = np.linalg.norm(direction, axis=1)
    names = ("x", "y", "z") if barrel else ("x", "y")
    width = np.sqrt(sum(widths[name] ** 2 for name in names))
    step = np.abs(rng.normal(0, width, len(length)))
    fraction = np.minimum(1.0, np.divide(step, length, out=np.zeros_like(step),
                                         where=length > 0))
    position = source.copy()
    position[moved] += fraction[:, None] * direction
    return position[:, 0], position[:, 1], position[:, 2], {
        "kept_training_position": int(np.count_nonzero(~moved)),
        "moved_whole_way": int(np.count_nonzero(fraction >= 1.0)),
    }


def replay_rows(short, pool, conditions, rng, widths=None):
    """Sampler-layout rows, unfilled condition rows and jitter statistics."""
    conditions = np.asarray(conditions)
    pick = pool.draw(condition_keys(conditions), rng)
    filled = pick >= 0
    pick = pick[filled]
    source = pool.rows[pick]
    log_e = np.log(source[:, 0])
    time, x, y, z = source[:, 4], source[:, 1], source[:, 2], source[:, 3]
    r = np.hypot(x, y)
    stats = None
    if widths:
        n = len(source)
        log_e = log_e + rng.normal(0, widths["logE"], n)
        time = np.sinh(np.arcsinh(time) + rng.normal(0, widths["asinh_t"], n))
        x, y, z, stats = jitter_positions(pool, pick, rng, widths, short in BARRELS)
        r = np.hypot(x, y)
    rows = np.column_stack([log_e, time, r, np.arctan2(y, x), z, conditions[filled, 1:5]])
    return rows.astype(np.float32), conditions[~filled], stats


def event_rng(seed, event_id, short, mode):
    return np.random.default_rng(
        [seed, zlib.crc32(event_id.encode()), COLLECTIONS.index(short), MODES.index(mode)])


def condition_events(conditions, split, event_ids=None):
    root = Path(conditions) / split
    found = sorted(path.name for path in root.iterdir() if path.is_dir())
    if not event_ids:
        return found
    missing = sorted(set(event_ids) - set(found))
    if missing:
        raise FileNotFoundError(f"no conditions for {missing}")
    return list(event_ids)


def replay(datasets, conditions, split, output, mode, seed, event_ids=None,
           memorization_reports=None):
    events = condition_events(conditions, split, event_ids)
    output = Path(output)
    pending = [event for event in events if not (output / split / event / "replay.json").exists()]
    if not pending:
        print("all events already replayed")
        return
    for event in pending:
        shutil.rmtree(output / split / f".{event}.partial", ignore_errors=True)
    for short in COLLECTIONS:
        widths = None
        if mode == "jitter":
            report = json.loads((Path(memorization_reports) / f"{short}.json").read_text())
            widths = jitter_widths(report)
        pool = TrainingPool(training_rows(short, datasets),
                            neighbours=NEIGHBOURS if widths else 0)
        for event in pending:
            work = output / split / f".{event}.partial"
            work.mkdir(parents=True, exist_ok=True)
            rows, unfilled, stats = replay_rows(
                short, pool,
                np.load(Path(conditions) / split / event / f"{short}_conditions.npy"),
                event_rng(seed, event, short, mode), widths)
            np.save(work / f"tabddpm_{short}_samples.npy", rows)
            if len(unfilled):
                np.save(work / f"tabddpm_{short}_unfilled_conditions.npy", unfilled)
            summary = work / "collections.jsonl"
            with summary.open("a") as stream:
                stream.write(json.dumps({
                    "collection": short, "requested": int(len(rows) + len(unfilled)),
                    "filled": int(len(rows)), "unfilled": int(len(unfilled)),
                    "jitter_widths": widths, "jitter": stats,
                }) + "\n")
            print(f"{event} {short}: {len(rows):,} replayed, {len(unfilled):,} unfilled",
                  flush=True)
    for event in pending:
        work = output / split / f".{event}.partial"
        collections = [json.loads(line) for line in
                       (work / "collections.jsonl").read_text().splitlines()]
        (work / "collections.jsonl").unlink()
        (work / "replay.json").write_text(json.dumps({
            "kind": "norm42_10pct_training_pool_replay",
            "mode": mode, "seed": seed, "event_id": event, "split": split,
            "datasets": str(Path(datasets).resolve()),
            "conditions": str(Path(conditions).resolve()),
            "memorization_reports": (str(Path(memorization_reports).resolve())
                                     if memorization_reports else None),
            "collections": collections,
        }, indent=2) + "\n")
        destination = output / split / event
        if destination.exists():
            raise FileExistsError(f"refusing to replace {destination}")
        work.rename(destination)


def training_rows(short, datasets):
    """Raw 10-column training-pool rows of one collection.

    A manifest with "pool": "all_rows" (prepare_replay.py --pool-data-root)
    uses every row of the data root, e.g. the whole Norm42 corpus behind the
    full-corpus model.
    """
    datasets = Path(datasets).resolve()
    manifest = json.loads((datasets / "dataset_manifest.json").read_text())
    data = np.load(Path(manifest["data_root"]) / f"{short}_data.npy", mmap_mode="r")
    if manifest.get("pool") == "all_rows":
        return np.asarray(data)
    rows = np.sort(np.load(datasets / short / "provenance" / "train_full_row_index.npy"))
    return np.asarray(data[rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", required=True, help="10%%-corpus datasets root")
    parser.add_argument("--conditions", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--event-id", action="append", default=[])
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--memorization-reports",
                        help="memorization_check.py JSON directory (jitter mode)")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--output", required=True, help="count_samples directory")
    args = parser.parse_args()
    if args.mode == "jitter" and not args.memorization_reports:
        parser.error("--mode jitter needs --memorization-reports")
    replay(args.datasets, args.conditions, args.split, args.output, args.mode,
           args.seed, args.event_id, args.memorization_reports)


if __name__ == "__main__":
    main()
