#!/usr/bin/env python3
"""Extract the SIM tracker hits of evaluation events from their ROOT sources.

Each event's sources are read from the paths and entries recorded in the
point's sources.json, with the raw-time selection used to build conditions
(t < 1e7 ns).  Rows use the raw Norm42 array layout and float32 precision,

    Edep, x, y, z, t, system, side, layer, module, sensor,

so a SIM hit that also appears in the training corpus reproduces its training
row exactly.  Per-sensor counts must equal the event's conditions.  One
``<event_id>.npz`` with one array per collection is written per event.

This does not use the Norm42 source-ID sidecar: that sidecar is not
row-aligned with the raw hit arrays.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from count_tracker_conditions import (  # noqa: E402
    COLLECTIONS, TRAINING_RAW_TIME_MAX_NS, decode_cell_ids,
)


def hits_from_branches(cell_ids, edep, x, y, z, time, system):
    """Raw-layout float32 rows for the hits passing the raw-time selection."""
    keep = np.asarray(time) < TRAINING_RAW_TIME_MAX_NS
    conditions = decode_cell_ids(np.asarray(cell_ids)[keep], system)
    return np.column_stack([
        np.asarray(edep)[keep], np.asarray(x)[keep], np.asarray(y)[keep],
        np.asarray(z)[keep], np.asarray(time)[keep], conditions,
    ]).astype(np.float32)


def read_source(path, entry):
    import uproot

    rows = {}
    with uproot.open(path) as root:
        events = root["events"]
        for short, (system, name) in COLLECTIONS.items():
            def branch(field):
                return np.asarray(events[name][f"{name}.{field}"].array(
                    entry_start=entry, entry_stop=entry + 1, library="ak")[0])
            rows[short] = hits_from_branches(
                branch("cellID"), branch("eDep"), branch("position.x"),
                branch("position.y"), branch("position.z"), branch("time"), system)
    return rows


def require_matching_conditions(short, rows, conditions):
    """Require the extracted hits to reproduce the event's sensor counts."""
    def counts(values):
        unique, n = np.unique(np.asarray(values, dtype=np.int64), axis=0, return_counts=True)
        return {tuple(row): int(c) for row, c in zip(unique, n)}
    extracted = counts(np.rint(rows[:, 5:10]))
    expected = counts(conditions)
    if extracted != expected:
        differing = sum(
            abs(extracted.get(key, 0) - expected.get(key, 0))
            for key in set(extracted) | set(expected))
        raise ValueError(f"{short}: extracted SIM hits differ from conditions "
                         f"by {differing} sensor counts")


def extract_event(point, event, output):
    destination = output / f"{event['event_id']}.npz"
    if destination.exists():
        print(f"{event['event_id']}: already extracted")
        return
    parts = {short: [] for short in COLLECTIONS}
    for polarity in ("MUPLUS", "MUMINUS"):
        for source in event["sources"][polarity]:
            for short, rows in read_source(source["path"], int(source["entry"])).items():
                parts[short].append(rows)
    arrays = {}
    for short in COLLECTIONS:
        rows = np.concatenate(parts[short]) if parts[short] else np.zeros((0, 10), np.float32)
        conditions = np.load(point / "conditions" / event["split"] / event["event_id"]
                             / f"{short}_conditions.npy")
        require_matching_conditions(short, rows, conditions)
        arrays[short] = rows
    partial = output / f".{event['event_id']}.partial.npz"
    np.savez(partial, **arrays)
    partial.replace(destination)
    print(f"{event['event_id']}: " + ", ".join(
        f"{short} {len(rows):,}" for short, rows in arrays.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--point", action="append", required=True,
                        help="Evaluation point with sources.json and conditions")
    parser.add_argument("--output", required=True, help="Directory of <event_id>.npz")
    parser.add_argument("--max-events", type=int)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    events = [
        (Path(point).resolve(), event)
        for point in args.point
        for event in json.loads((Path(point) / "sources.json").read_text())["events"]
    ]
    for point, event in events[:args.max_events] if args.max_events else events:
        extract_event(point, event, output)


if __name__ == "__main__":
    main()
