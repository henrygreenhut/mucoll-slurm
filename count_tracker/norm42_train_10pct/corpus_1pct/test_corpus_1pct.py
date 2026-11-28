#!/usr/bin/env python3
"""Unit tests for the nested 1%-corpus datasets and evaluation plan."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "occupancy_extension"))

import build_nested_datasets as bnd  # noqa: E402
import plan_task  # noqa: E402
import prepare_eval as pe  # noqa: E402
import train_collection  # noqa: E402


def write_parent(root, rng, n_classes=400, rows=4000):
    sources = {"MUPLUS": [{"source_id": 6666 + c} for c in range(30)],
               "MUMINUS": [{"source_id": c} for c in range(30)]}
    ids = np.array([row["source_id"] for p in bnd.POLARITIES for row in sources[p]])
    source_manifest = root / "sources.json"
    source_manifest.write_text(json.dumps({"sources": sources}))
    datasets = root / "datasets"
    for short in bnd.COLLECTIONS:
        parent = datasets / short
        (parent / "dataset").mkdir(parents=True)
        (parent / "provenance").mkdir()
        y = np.concatenate([np.arange(n_classes), rng.integers(n_classes, size=rows - n_classes)])
        train, val = np.arange(rows - 1000), np.arange(rows - 1000, rows)
        source = rng.choice(ids, size=rows).astype(np.int32)
        x = rng.normal(size=(rows, 5)).astype(np.float32)
        for name, values in (("X_num_train", x[train]), ("X_num_val", x[val]),
                             ("y_train", y[train].astype(np.int64)),
                             ("y_val", y[val].astype(np.int64))):
            np.save(parent / "dataset" / f"{name}.npy", values)
        for name, values in (("train_full_row_index", train), ("val_full_row_index", val),
                             ("train_source_id", source[train]), ("val_source_id", source[val])):
            np.save(parent / "provenance" / f"{name}.npy", values)
        np.save(parent / "y_lookup.npy", np.column_stack(
            [np.zeros(n_classes), np.zeros(n_classes), np.arange(n_classes),
             np.zeros(n_classes)]).astype(np.int64))
    (datasets / "dataset_manifest.json").write_text(json.dumps({
        "source_manifest": str(source_manifest), "data_root": "/raw",
        "source_id_root": "/ids"}))
    return datasets, source_manifest


class TestNestedDatasets(unittest.TestCase):
    def test_subset_keeps_selected_sources_and_tops_up_missing_classes(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            datasets, sources = write_parent(root, rng)
            output = root / "nested"
            bnd.build(datasets, sources, output, 3, 42, "1pct")
            manifest = json.loads((output / "dataset_manifest.json").read_text())
            selected = sum(manifest["selected_source_ids"].values(), [])
            self.assertEqual(len(selected), 6)
            self.assertEqual(manifest["data_root"], "/raw")
            for short in bnd.COLLECTIONS:
                parent, child = datasets / short, output / short
                parent_x = np.load(parent / "dataset" / "X_num_train.npy")
                parent_rows = np.load(child / "provenance" / "train_parent_row.npy")
                np.testing.assert_array_equal(
                    np.load(child / "dataset" / "X_num_train.npy"), parent_x[parent_rows])
                child_sources = np.load(child / "provenance" / "train_source_id.npy")
                split = json.loads((child / "split_manifest.json").read_text())
                outside = ~np.isin(child_sources, selected)
                self.assertEqual(outside.sum(), sum(
                    1 for c in split["topup_classes"]
                    if not np.isin(np.load(parent / "provenance" / "train_source_id.npy")[
                        np.load(parent / "dataset" / "y_train.npy") == c], selected).any()))
                self.assertEqual(split["split"]["topup_rows"], len(split["topup_classes"]))
                self.assertTrue(np.all(np.isin(
                    np.load(child / "provenance" / "val_source_id.npy"), selected)))
                np.testing.assert_array_equal(np.load(child / "y_lookup.npy"),
                                              np.load(parent / "y_lookup.npy"))
                train_collection.validate_dataset(output, short)
            self.assertGreater(sum(r["topup_rows"] for r in manifest["collections"].values()), 0)
            with self.assertRaises(FileExistsError):
                bnd.build(datasets, sources, output, 3, 42, "1pct")

    def test_source_selection_is_deterministic_and_nested(self):
        sources = {"sources": {p: [{"source_id": i + (6666 if p == "MUPLUS" else 0)}
                                   for i in range(167)] for p in bnd.POLARITIES}}
        first = bnd.select_source_ids(sources, 17, 42)
        self.assertEqual(first, bnd.select_source_ids(sources, 17, 42))
        self.assertNotEqual(first, bnd.select_source_ids(sources, 17, 43))
        for polarity in bnd.POLARITIES:
            available = {row["source_id"] for row in sources["sources"][polarity]}
            self.assertEqual(len(set(first[polarity])), 17)
            self.assertTrue(set(first[polarity]) <= available)

    def test_model_name_carries_the_corpus(self):
        self.assertIn("norm42_1pct_", train_collection.model_name("VBC", "1pct"))
        self.assertIn("norm42_10pct_", train_collection.model_name("VBC"))


class TestEvalPlan(unittest.TestCase):
    def test_plan_keeps_only_requested_points(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reuse = root / "reuse"
            points = []
            for tag, files, reco in (("n0010", 10, "unsplit"), ("n0017", 17, "unsplit"),
                                     ("n0036", 36, "five-region"), ("n0129", 129, "five-region")):
                (reuse / tag / "conditions").mkdir(parents=True)
                (reuse / tag / "sources.json").write_text("{}")
                points.append({"tag": tag, "sim_source_point": f"/sim/{tag}",
                               "reconstruction": reco, "files_per_polarity": files,
                               "fraction_of_full_bx_reference": files / 1666,
                               "events": [{"event_id": f"{tag}_{i}", "split": "test"}
                                          for i in range(5)],
                               "training_overlap": []})
            (reuse / "plan.json").write_text(json.dumps({"points": points}))
            plan = pe.prepare(root / "eval", reuse / "plan.json")
            self.assertEqual([p["tag"] for p in plan["points"]], ["n0010", "n0017", "n0129"])
            self.assertTrue((root / "eval" / "n0129" / "conditions").is_symlink())
            written = json.loads((root / "eval" / "plan.json").read_text())
            self.assertEqual(len(plan_task.tasks(written, "event")), 15)
            self.assertEqual(len(plan_task.tasks(written, "region")), 25)
            with self.assertRaises(KeyError):
                pe.prepare(root / "eval2", reuse / "plan.json", ("n0464",))


if __name__ == "__main__":
    unittest.main()
