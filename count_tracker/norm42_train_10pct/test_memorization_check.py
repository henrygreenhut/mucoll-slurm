#!/usr/bin/env python3
"""Unit tests for the nearest-neighbour memorization check."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import memorization_check as mc


def raw_rows(rng, n, sensors):
    """Synthetic raw Norm42 rows spread over the given (side, layer, module, sensor)."""
    sensor = sensors[rng.integers(len(sensors), size=n)]
    rows = np.zeros((n, 10))
    rows[:, 0] = rng.uniform(1e-6, 1e-4, n)
    rows[:, 1] = 30 + 5 * sensor[:, 2] + rng.normal(0, 1, n)
    rows[:, 2] = rng.normal(0, 1, n)
    rows[:, 3] = rng.normal(0, 20, n)
    rows[:, 4] = rng.normal(0.5, 0.2, n)
    rows[:, 5] = 1
    rows[:, 6:10] = sensor
    return rows


def as_generated(raw):
    """Sampler-format rows reproducing raw rows exactly."""
    r = np.hypot(raw[:, 1], raw[:, 2])
    phi = np.arctan2(raw[:, 2], raw[:, 1])
    return np.column_stack([np.log(raw[:, 0]), raw[:, 4], r, phi, raw[:, 3], raw[:, 6:10]])


class TestHelpers(unittest.TestCase):
    def test_sensor_keys_are_unique_and_range_checked(self):
        coords = np.array([[0, 1, 2, 3], [0, 1, 3, 2], [-1, 1, 2, 3], [1, 1, 2, 3]])
        keys = mc.sensor_keys(*coords.T)
        self.assertEqual(len(np.unique(keys)), len(coords))
        with self.assertRaises(ValueError):
            mc.sensor_keys([0], [300], [0], [0])

    def test_nearest_respects_sensors_and_matches_brute_force(self):
        rng = np.random.default_rng(1)
        pool = rng.normal(size=(200, 5))
        pool_keys = rng.integers(3, size=200)
        query = rng.normal(size=(50, 5))
        query_keys = rng.integers(4, size=50)   # key 3 has no pool rows
        distance, index = mc.nearest_in_sensor(pool, pool_keys, query, query_keys, k=2)
        for row in range(len(query)):
            same = np.flatnonzero(pool_keys == query_keys[row])
            if not len(same):
                self.assertTrue(np.all(np.isinf(distance[row])))
                self.assertTrue(np.all(index[row] == -1))
                continue
            brute = np.linalg.norm(pool[same] - query[row], axis=1)
            self.assertAlmostEqual(distance[row, 0], brute.min())
            self.assertEqual(pool_keys[index[row, 0]], query_keys[row])
            self.assertAlmostEqual(distance[row, 1], np.sort(brute)[1])

    def test_within_event_neighbour_distance_stays_in_event_and_sensor(self):
        values = np.array([[0.0] * 5, [0.0] * 5, [1.0] * 5, [0.0] * 5, [3.0] * 5])
        keys = np.array([7, 7, 7, 7, 8])
        events = np.array([0, 0, 1, 1, 0])
        distance = mc.within_event_neighbour_distance(values, keys, events)
        # Rows 0 and 1 duplicate each other; rows 2 and 3 share an event and
        # sensor at distance sqrt(5); row 4 is alone in its sensor.
        np.testing.assert_allclose(distance[:4], [0, 0, np.sqrt(5), np.sqrt(5)])
        self.assertTrue(np.isinf(distance[4]))

    def test_within_sensor_scales_flags_constant_feature(self):
        rng = np.random.default_rng(2)
        values = rng.normal(size=(400, 5)) * np.array([1, 2, 3, 4, 0])
        keys = rng.integers(4, size=400)
        scales, degenerate = mc.within_sensor_scales(values, keys)
        self.assertEqual(degenerate, ["z"])
        self.assertEqual(scales[-1], 1.0)
        self.assertTrue(np.all(np.abs(scales[:4] / [1, 2, 3, 4] - 1) < 0.25))

    def test_key_count_difference(self):
        self.assertEqual(mc.key_count_difference(np.array([1, 1, 2]), np.array([1, 2, 2])), 2)
        self.assertEqual(mc.key_count_difference(np.array([3, 1]), np.array([1, 3])), 0)


class TestEndToEnd(unittest.TestCase):
    def test_replayed_hits_are_flagged_and_fresh_sim_is_not(self):
        rng = np.random.default_rng(3)
        sensors = np.array([[0, 0, m, s] for m in range(4) for s in range(2)])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_root = root / "raw"
            raw_root.mkdir()
            data = raw_rows(rng, 3000, sensors).astype(np.float32)
            np.save(raw_root / "VBC_data.npy", data)

            datasets = root / "datasets"
            provenance = datasets / "VBC" / "provenance"
            provenance.mkdir(parents=True)
            order = rng.permutation(3000)
            np.save(provenance / "train_full_row_index.npy", np.sort(order[:2400]))
            np.save(provenance / "val_full_row_index.npy", np.sort(order[2400:]))
            (datasets / "dataset_manifest.json").write_text(json.dumps({
                "data_root": str(raw_root)}))
            train = data[np.sort(order[:2400])].astype(np.float64)

            # Fresh SIM hits, except for four leaked training rows.
            fresh = raw_rows(rng, 400, sensors).astype(np.float32).astype(np.float64)
            fresh[:4] = train[:4]
            sim_hits = root / "sim_hits"
            sim_hits.mkdir()
            event_id = "evt0"
            np.savez(sim_hits / f"{event_id}.npz", VBC=fresh.astype(np.float32))

            # The generated hits are exact replays of training hits drawn in
            # the SIM event's sensors.
            point = root / "point"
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
            (point / "sources.json").write_text(json.dumps({"events": [{
                "event_id": event_id, "split": "test", "sources": {},
            }]}))

            report = mc.check_collection("VBC", datasets, [point], sim_hits)

        (event,) = report["events"]
        self.assertEqual(event["sim_hits"], 400)
        self.assertEqual(event["sim_vs_requested_sensor_count_difference"], 0)
        arms = report["arms"]
        self.assertAlmostEqual(arms["sim"]["exact_match_fraction"], 4 / 400)
        self.assertGreater(arms["generated"]["near_copy_fraction"], 0.99)
        self.assertLess(arms["sim"]["near_copy_fraction"], 0.2)
        self.assertLess(report["generated_over_sim_median_d1"], 0.01)
        # Replaying 50 hits per sensor from a 300-hit pool repeats ~15% of them.
        self.assertGreater(arms["generated"]["within_event_near_duplicate_fraction"], 0.05)
        self.assertLess(arms["sim"]["within_event_near_duplicate_fraction"], 0.02)


if __name__ == "__main__":
    unittest.main()
