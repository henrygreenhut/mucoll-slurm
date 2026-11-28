#!/usr/bin/env python3
"""Materialize the exact raw rows behind the 10%-corpus train/validation split."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


COLLECTIONS = {
    "VBC": "VertexBarrelCollection",
    "VEC": "VertexEndcapCollection",
    "ITBC": "InnerTrackerBarrelCollection",
    "ITEC": "InnerTrackerEndcapCollection",
    "OTBC": "OuterTrackerBarrelCollection",
    "OTEC": "OuterTrackerEndcapCollection",
}
EVENTS = ("train_only", "train_plus_val")
FULL_BX_FRACTION = 167 / 1666


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_indices(path):
    values = np.load(path, allow_pickle=False)
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError(f"{path}: expected a one-dimensional integer array")
    values = np.asarray(values, dtype=np.int64)
    if len(values) != len(np.unique(values)) or np.any(values < 0):
        raise ValueError(f"{path}: indices are negative or duplicated")
    return values


def prepare(datasets, output):
    datasets = Path(datasets).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to replace {output}")
    dataset_manifest_path = datasets / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text())
    data_root = Path(dataset_manifest["data_root"]).resolve()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".exact_training_rows_", dir=output.parent) as tmp:
        work = Path(tmp)
        for event in EVENTS:
            (work / event).mkdir(parents=True)
        collections = {}
        event_totals = {event: 0 for event in EVENTS}

        for short, collection in COLLECTIONS.items():
            raw_path = data_root / f"{short}_data.npy"
            raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
            if raw.ndim != 2 or raw.shape[1] != 10 or raw.dtype != np.float32:
                raise ValueError(f"{raw_path}: expected float32 (N, 10), got {raw.shape} {raw.dtype}")

            provenance = datasets / short / "provenance"
            train_path = provenance / "train_full_row_index.npy"
            val_path = provenance / "val_full_row_index.npy"
            train = load_indices(train_path)
            val = load_indices(val_path)
            if np.any(train >= len(raw)) or np.any(val >= len(raw)):
                raise ValueError(f"{short}: provenance index exceeds raw array")
            if len(np.intersect1d(train, val)):
                raise ValueError(f"{short}: train and validation indices overlap")

            indices = {
                "train_only": np.sort(train),
                "train_plus_val": np.sort(np.concatenate((train, val))),
            }
            saved = {}
            for event, rows in indices.items():
                values = np.asarray(raw[rows], dtype=np.float32)
                if not np.all(np.isfinite(values)) or np.any(values[:, 0] < 0):
                    raise ValueError(f"{short}/{event}: invalid raw hit values")
                labels = values[:, 5:10]
                if not np.array_equal(labels, np.rint(labels)):
                    raise ValueError(f"{short}/{event}: nonintegral sensor labels")
                destination = work / event / f"{collection}_SimTrackerHit_conditional_reco9_0.npy"
                np.save(destination, values, allow_pickle=False)
                saved[event] = {
                    "path": str(destination.relative_to(work)),
                    "rows": int(len(values)),
                    "sha256": sha256(destination),
                }
                event_totals[event] += len(values)

            collections[short] = {
                "collection": collection,
                "raw_input": str(raw_path),
                "raw_input_sha256": sha256(raw_path),
                "train_full_row_index": str(train_path),
                "train_full_row_index_sha256": sha256(train_path),
                "val_full_row_index": str(val_path),
                "val_full_row_index_sha256": sha256(val_path),
                "train_rows": int(len(train)),
                "validation_rows": int(len(val)),
                "events": saved,
            }
            print(f"{short}: train {len(train):,}, train+val {len(train) + len(val):,}", flush=True)

        development_hits = event_totals["train_plus_val"]
        manifest = {
            "schema_version": 1,
            "kind": "norm42_10pct_exact_training_row_events",
            "description": (
                "Exact raw Norm42 input rows selected by the saved full-row provenance; "
                "physical ROOT/source identities are unknown because the source-ID sidecar "
                "was not aligned to these arrays."
            ),
            "datasets": str(datasets),
            "dataset_manifest": str(dataset_manifest_path),
            "dataset_manifest_sha256": sha256(dataset_manifest_path),
            "data_root": str(data_root),
            "events": {
                "train_only": {
                    "meaning": "rows that contributed gradients",
                    "hits": int(event_totals["train_only"]),
                    "fraction_of_parent_row_pool": event_totals["train_only"] / development_hits,
                    "nominal_bx_fraction_by_parent_hit_ratio": (
                        FULL_BX_FRACTION * event_totals["train_only"] / development_hits
                    ),
                },
                "train_plus_val": {
                    "meaning": "complete row pool before the row-level 80/20 split",
                    "hits": int(development_hits),
                    "nominal_bx_fraction": FULL_BX_FRACTION,
                },
            },
            "columns": ["Edep", "x", "y", "z", "time", "system", "side", "layer", "module", "sensor"],
            "cell_id_policy": "pack recorded sensor labels directly; no geometric reassignment",
            "collections": collections,
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(work, output)
    print(f"prepared exact row events -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    prepare(args.datasets, args.output)


if __name__ == "__main__":
    main()
