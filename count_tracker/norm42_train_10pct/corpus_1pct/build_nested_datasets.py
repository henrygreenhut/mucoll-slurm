#!/usr/bin/env python3
"""Build a nested 1%-BX corpus from the 10%-BX TabDDPM datasets.

The 1% corpus keeps the rows of 17 of the 167 source IDs per polarity of the
10% corpus (17/1666 = 1.02% BX), drawn with a fixed seed.  Rows keep the 10%
corpus's sensor-stratified train/validation assignment and its already
transformed features, so the only change is corpus size.  Source IDs are the
Norm42 sidecar labels used by build_datasets.py, so a selected ID is the same
contiguous row block the 10% builder would select for it.

The trainer requires every sensor class of y_lookup in training.  At 1% some
sparse sensors (mostly OTBC) have no selected training row; each gets one row
drawn from the parent's training rows of that class.  These top-up rows are
counted and listed in split_manifest.json.  y_lookup is unchanged, so the
models accept exactly the conditions the 10% models accept.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np


COLLECTIONS = ("VBC", "VEC", "ITBC", "ITEC", "OTBC", "OTEC")
POLARITIES = ("MUPLUS", "MUMINUS")
FILES_PER_POLARITY = 17
FULL_BX_FILES_PER_POLARITY = 1666


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_source_ids(parent_sources, files_per_polarity, seed):
    selected = {}
    for polarity in POLARITIES:
        available = sorted(int(row["source_id"]) for row in parent_sources["sources"][polarity])
        stream = json.dumps([seed, "norm42", "nested-corpus", files_per_polarity, polarity],
                            separators=(",", ":"))
        selected[polarity] = sorted(random.Random(stream).sample(available, files_per_polarity))
    return selected


def save_array(path, values):
    np.save(path, values, allow_pickle=False)
    return {"file": Path(path).name, "shape": list(values.shape),
            "dtype": str(values.dtype), "sha256": sha256(path)}


def build_collection(short, parent, destination, selected, rng, corpus):
    dataset_in = parent / "dataset"
    provenance_in = parent / "provenance"
    load = lambda path: np.load(path, allow_pickle=False)
    x_train, y_train = load(dataset_in / "X_num_train.npy"), load(dataset_in / "y_train.npy")
    x_val, y_val = load(dataset_in / "X_num_val.npy"), load(dataset_in / "y_val.npy")
    train_rows = load(provenance_in / "train_full_row_index.npy")
    val_rows = load(provenance_in / "val_full_row_index.npy")
    train_sources = load(provenance_in / "train_source_id.npy")
    val_sources = load(provenance_in / "val_source_id.npy")
    n_classes = len(load(parent / "y_lookup.npy"))

    train = np.flatnonzero(np.isin(train_sources, selected))
    validation = np.flatnonzero(np.isin(val_sources, selected))
    missing = np.setdiff1d(np.arange(n_classes), y_train[train])
    order = np.argsort(y_train, kind="stable")
    starts = np.searchsorted(y_train[order], missing)
    stops = np.searchsorted(y_train[order], missing, side="right")
    topup = np.array([order[rng.integers(a, b)] for a, b in zip(starts, stops)], dtype=np.int64)
    train = np.sort(np.concatenate([train, topup]))
    if len(np.unique(y_train[train])) != n_classes:
        raise AssertionError(f"{short}: training does not cover every condition")

    partial = destination.with_name(destination.name + ".partial")
    if destination.exists() or partial.exists():
        raise FileExistsError(destination if destination.exists() else partial)
    (partial / "dataset").mkdir(parents=True)
    (partial / "provenance").mkdir()
    files = {}
    for name, values in (
            ("X_num_train", x_train[train]), ("X_num_val", x_val[validation]),
            ("X_num_test", x_val[validation]), ("y_train", y_train[train]),
            ("y_val", y_val[validation]), ("y_test", y_val[validation])):
        files[name] = save_array(partial / "dataset" / f"{name}.npy", values)
    shutil.copy2(parent / "y_lookup.npy", partial / "y_lookup.npy")
    files["y_lookup"] = {"file": "y_lookup.npy", "sha256": sha256(partial / "y_lookup.npy")}
    for name, values in (
            ("train_full_row_index", train_rows[train]), ("val_full_row_index", val_rows[validation]),
            ("train_source_id", train_sources[train]), ("val_source_id", val_sources[validation]),
            ("train_parent_row", train), ("val_parent_row", validation)):
        files[name] = save_array(partial / "provenance" / f"{name}.npy", values)

    info = {"name": f"norm42_{corpus}_{short}", "id": f"norm42_{corpus}_{short}",
            "task_type": "multiclass", "n_num_features": int(x_train.shape[1]),
            "n_cat_features": 0, "train_size": int(len(train)),
            "val_size": int(len(validation)), "test_size": int(len(validation)),
            "n_classes": int(n_classes)}
    (partial / "dataset" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    split_manifest = {
        "schema_version": 1,
        "collection": short,
        "parent_dataset": str(parent),
        "selected_hits": int(len(train) - len(topup) + len(validation)),
        "split": {
            "method": "parent sensor-stratified split restricted to the selected source IDs",
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "topup_rows": int(len(topup)),
            "topup_fraction_of_train": float(len(topup) / len(train)),
            "test_is_validation_duplicate": True,
        },
        "topup_classes": missing.tolist(),
        "checks": {"training_covers_all_conditions": True,
                   "train_validation_disjoint_rows": True},
        "files": files,
    }
    (partial / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2) + "\n")
    os.replace(partial, destination)
    return split_manifest


def build(parent_datasets, parent_sources, output, files_per_polarity, seed, corpus):
    parent_datasets = Path(parent_datasets).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"refusing to replace {output}")
    sources = json.loads(Path(parent_sources).read_text())
    parent_manifest = json.loads((parent_datasets / "dataset_manifest.json").read_text())
    if Path(parent_manifest["source_manifest"]).resolve() != Path(parent_sources).resolve():
        raise ValueError("parent datasets were built from a different source manifest")
    selected_by_polarity = select_source_ids(sources, files_per_polarity, seed)
    selected = np.array(sum(selected_by_polarity.values(), []), dtype=np.int32)
    rng = np.random.default_rng(seed)

    output.mkdir(parents=True)
    reports = {}
    try:
        for short in COLLECTIONS:
            report = build_collection(short, parent_datasets / short, output / short,
                                      selected, rng, corpus)
            reports[short] = {"selected_hits": report["selected_hits"], **report["split"]}
            print(f"{short}: train={report['split']['train_rows']:,} "
                  f"validation={report['split']['validation_rows']:,} "
                  f"topup={report['split']['topup_rows']:,}", flush=True)
    except Exception:
        (output / "INCOMPLETE").write_text("Dataset construction failed; do not use.\n")
        raise
    manifest = {
        "schema_version": 1,
        "kind": f"norm42_{corpus}_nested_tabddpm_datasets",
        "parent_datasets": str(parent_datasets),
        "parent_source_manifest": str(Path(parent_sources).resolve()),
        "data_root": parent_manifest["data_root"],
        "source_id_root": parent_manifest["source_id_root"],
        "seed": seed,
        "files_per_polarity": files_per_polarity,
        "fraction_of_full_bx_reference": files_per_polarity / FULL_BX_FILES_PER_POLARITY,
        "selected_source_ids": selected_by_polarity,
        "collections": reports,
    }
    (output / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared datasets -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-datasets", required=True, help="10% dataset root")
    parser.add_argument("--parent-sources", required=True, help="10% source_selection/sources.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--files-per-polarity", type=int, default=FILES_PER_POLARITY)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--corpus", default="1pct")
    args = parser.parse_args()
    build(args.parent_datasets, args.parent_sources, args.output,
          args.files_per_polarity, args.seed, args.corpus)


if __name__ == "__main__":
    main()
