#!/usr/bin/env python3
"""Unit tests for the training-pool coverage check."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import coverage_check as cc
import memorization_check as mc
from test_memorization_check import as_generated, raw_rows


def write_corpus(root, rng, sensors, n=3000):
    raw_root = root / "raw"
    raw_root.mkdir()
    data = raw_rows(rng, n, sensors).astype(np.float32)
    np.save(raw_root / "VBC_data.npy", data)
    provenance = root / "datasets" / "VBC" / "provenance"
    provenance.mkdir(parents=True)
    order = rng.permutation(n)
    np.save(provenance / "train_full_row_index.npy", np.sort(order[:2400]))
    np.save(provenance / "val_full_row_index.npy", np.sort(order[2400:]))
    (root / "datasets" / "dataset_manifest.json").write_text(
        json.dumps({"data_root": str(raw_root)}))
    return data[np.sort(order[:2400])].astype(np.float64)


def write_point(root, name, files, events, rng, train, sensors, leaked=0):
    """A point whose generated hits replay training hits and SIM hits are fresh."""
    point, sims = root / name, root / f"sim_{name}"
    sims.mkdir()
    manifest = []
    for number, size in enumerate(events):
        event_id = f"evt{number}"
        fresh = raw_rows(rng, size, sensors).astype(np.float32).astype(np.float64)
        fresh[:leaked] = train[:leaked]
        fresh[:leaked, 1] += 1e-6 * np.abs(fresh[:leaked, 1])   # float32-level round trip
        np.savez(sims / f"{event_id}.npz", VBC=fresh.astype(np.float32))
        replay = np.empty_like(fresh)
        for row, sensor in enumerate(fresh[:, 6:10]):
            same = np.flatnonzero(np.all(train[:, 6:10] == sensor, axis=1))
            replay[row] = train[rng.choice(same)]
        for sub in ("count_samples", "conditions"):
            (point / sub / "test" / event_id).mkdir(parents=True)
        np.save(point / "count_samples" / "test" / event_id / "tabddpm_VBC_samples.npy",
                as_generated(replay).astype(np.float32))
        np.save(point / "conditions" / "test" / event_id / "VBC_conditions.npy",
                fresh[:, 5:10].astype(np.int64))
        manifest.append({"event_id": event_id, "split": "test", "sources": {}})
    (point / "sources.json").write_text(json.dumps(
        {"n_files_per_polarity": files, "events": manifest}))
    return point, sims


class TestHelpers(unittest.TestCase):
    def test_coverage_matches_brute_force(self):
        rng = np.random.default_rng(4)
        pool, pool_keys = rng.normal(size=(300, 3)), rng.integers(3, size=300)
        hits, hit_keys = rng.normal(size=(40, 3)), rng.integers(2, size=40)
        radii = [0.3, 1.0]
        got = cc.coverage(pool, pool_keys, hits, hit_keys, radii)
        nearest = np.array([
            np.linalg.norm(hits[hit_keys == key] - row, axis=1).min()
            if np.any(hit_keys == key) else np.inf
            for row, key in zip(pool, pool_keys)])
        np.testing.assert_allclose(got, [np.mean(nearest < r) for r in radii])
        self.assertEqual(cc.coverage(pool, pool_keys, hits[:0], hit_keys[:0], radii),
                         [0.0, 0.0])

    def test_endcap_plane_normal_is_dropped(self):
        self.assertEqual(mc.collection_features("OTEC"), ("logE", "asinh_t", "x", "y"))
        self.assertEqual(mc.collection_features("OTBC"), mc.FEATURES)


class TestEndToEnd(unittest.TestCase):
    def test_replay_covers_more_training_hits_than_fresh_sim(self):
        rng = np.random.default_rng(5)
        sensors = np.array([[0, 0, m, s] for m in range(4) for s in range(2)])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = write_corpus(root, rng, sensors)
            low = write_point(root, "low", 10, [100, 100], rng, train, sensors)
            high = write_point(root, "high", 167, [2400], rng, train, sensors, leaked=50)
            report = cc.check_collection("VBC", root / "datasets", [high[0], low[0]],
                                         [high[1], low[1]])
        low_row, high_row = report["points"]
        self.assertEqual([low_row["files_per_polarity"], high_row["files_per_polarity"]],
                         [10, 167])
        self.assertAlmostEqual(high_row["event_hits_over_training_pool"], 1.0)
        for row in report["points"]:
            gen, sim = row["arms"]["generated"], row["arms"]["sim_unleaked"]
            self.assertGreater(gen["near_copy_fraction"], 0.99)
            self.assertEqual(sim["float_copy_fraction"], 0.0)
            self.assertGreater(gen["coverage"]["0.1"], 5 * sim["coverage"]["0.1"])
        # Replaying the pool once covers ~1 - 1/e of it; a small event far less.
        self.assertGreater(high_row["arms"]["generated"]["coverage"]["0.1"], 0.55)
        self.assertLess(low_row["arms"]["generated"]["coverage"]["0.1"], 0.1)
        self.assertAlmostEqual(high_row["arms"]["sim"]["float_copy_fraction"], 50 / 2400)
        self.assertGreater(high_row["arms"]["sim"]["coverage"]["0.1"],
                           high_row["arms"]["sim_unleaked"]["coverage"]["0.1"])


if __name__ == "__main__":
    unittest.main()
