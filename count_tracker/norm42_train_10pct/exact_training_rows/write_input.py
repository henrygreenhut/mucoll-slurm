#!/usr/bin/env python3
"""Write one BIB-only EDM4hep event from exact raw training rows."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from count_tracker_conditions import CELL_ID_ENCODING, COLLECTIONS, sensor_counts  # noqa: E402
from count_tracker_input import append_count_hits, hit_counts  # noqa: E402


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(prepared, event, output):
    import edm4hep
    import podio
    from podio.root_io import Reader, Writer

    prepared = Path(prepared).resolve()
    output = Path(output).resolve()
    manifest = json.loads((prepared / "manifest.json").read_text())
    if manifest.get("kind") != "norm42_10pct_exact_training_row_events":
        raise ValueError("unexpected prepared-row manifest")
    if event not in manifest["events"]:
        raise ValueError(f"unknown event: {event}")
    arrays = prepared / event
    expected = {}
    for short, (_system, collection) in COLLECTIONS.items():
        path = arrays / f"{collection}_SimTrackerHit_conditional_reco9_0.npy"
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        expected[short] = sensor_counts(np.rint(rows[:, 5:10]).astype(np.int64))

    frame = podio.Frame()
    headers = edm4hep.EventHeaderCollection()
    header = headers.create()
    header.setEventNumber(0)
    header.setRunNumber(0)
    header.setTimeStamp(0)
    frame.put(headers, "EventHeader")
    collections = {short: edm4hep.SimTrackerHitCollection() for short in COLLECTIONS}
    provenance, targets = append_count_hits(collections, arrays, expected, tolerance=0.0)
    for short, (system, name) in COLLECTIONS.items():
        if hit_counts(collections[short], system) != targets[short]:
            raise ValueError(f"{short}: serialized occupancy differs from exact rows")
        frame.put(collections[short], name)

    metadata = podio.Frame()
    for _, name in COLLECTIONS.values():
        metadata.put_parameter(f"{name}__CellIDEncoding", CELL_ID_ENCODING)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to replace {output}")
    with tempfile.TemporaryDirectory(prefix=".exact_training_input_", dir=output.parent) as tmp:
        work = Path(tmp)
        root_path = work / "input.edm4hep.root"
        writer = Writer(str(root_path))
        writer.write_frame(metadata, "metadata")
        writer.write_frame(frame, "events")
        writer._writer.finish()
        del writer
        reader = Reader(str(root_path))
        frames = reader.get("events")
        if len(frames) != 1:
            raise ValueError("expected exactly one serialized event")
        check = frames[0]
        for short, (system, name) in COLLECTIONS.items():
            if hit_counts(check.get(name), system) != targets[short]:
                raise ValueError(f"{short}: serialized file changed occupancy")
        del check, frames, reader
        report = {
            "kind": "norm42_10pct_exact_training_row_input",
            "event": event,
            "meaning": manifest["events"][event]["meaning"],
            "prepared_manifest": str(prepared / "manifest.json"),
            "prepared_manifest_sha256": sha256(prepared / "manifest.json"),
            "physical_event_boundaries": False,
            "physical_source_identity_known": False,
            "cell_id_policy": manifest["cell_id_policy"],
            "hits": {short: int(sum(counts.values())) for short, counts in targets.items()},
            "arrays": provenance,
            "input_sha256": sha256(root_path),
        }
        (work / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        work.rename(output)
    print(f"wrote {event} -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--event", choices=("train_only", "train_plus_val"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write(args.prepared, args.event, args.output)


if __name__ == "__main__":
    main()
