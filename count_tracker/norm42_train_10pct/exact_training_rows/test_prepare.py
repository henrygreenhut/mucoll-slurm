#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import prepare


class PrepareTest(unittest.TestCase):
    def test_materializes_exact_indexed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            datasets = root / "datasets"
            data.mkdir()
            datasets.mkdir()
            (datasets / "dataset_manifest.json").write_text(json.dumps({"data_root": str(data)}))
            expected = {}
            for offset, (short, _collection) in enumerate(prepare.COLLECTIONS.items()):
                raw = np.arange(60, dtype=np.float32).reshape(6, 10) + offset * 100
                raw[:, 0] += 1
                raw[:, 5:10] = np.array([1, 0, 2, 3, 4], dtype=np.float32)
                np.save(data / f"{short}_data.npy", raw)
                provenance = datasets / short / "provenance"
                provenance.mkdir(parents=True)
                np.save(provenance / "train_full_row_index.npy", np.array([4, 1], np.int64))
                np.save(provenance / "val_full_row_index.npy", np.array([3], np.int64))
                expected[short] = raw
            output = root / "output"
            prepare.prepare(datasets, output)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["events"]["train_only"]["hits"], 12)
            self.assertEqual(manifest["events"]["train_plus_val"]["hits"], 18)
            for short, collection in prepare.COLLECTIONS.items():
                train = np.load(output / "train_only" / f"{collection}_SimTrackerHit_conditional_reco9_0.npy")
                complete = np.load(output / "train_plus_val" / f"{collection}_SimTrackerHit_conditional_reco9_0.npy")
                np.testing.assert_array_equal(train, expected[short][[1, 4]])
                np.testing.assert_array_equal(complete, expected[short][[1, 3, 4]])


if __name__ == "__main__":
    unittest.main()
