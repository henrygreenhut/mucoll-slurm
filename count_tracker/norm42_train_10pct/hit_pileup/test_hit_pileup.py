#!/usr/bin/env python3
"""Unit tests for the pile-up study."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import hit_distributions as hd  # noqa: E402
import hit_proximity as hp  # noqa: E402
import spec  # noqa: E402
import track_hit_usage as thu  # noqa: E402
from test_memorization_check import as_generated, raw_rows  # noqa: E402


SENSORS = np.array([[0, 0, m, s] for m in range(4) for s in range(2)])


class TestProximity(unittest.TestCase):
    def test_neighbour_stats_counts_duplicates_and_respects_sensors(self):
        xyz = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0.02], [5, 5, 5], [0, 0, 0.001]], float)
        time = np.array([0, 0, 0, 0, 5.0])
        keys = np.array([1, 1, 1, 1, 2])         # the last hit is alone in its sensor
        stats = hp.neighbour_stats(xyz, time, keys)
        self.assertAlmostEqual(stats["exact_duplicate_fraction"], 2 / 5)
        self.assertAlmostEqual(stats["lone_fraction"], 1 / 5)
        self.assertAlmostEqual(stats["within_mm"]["0.025"], 3 / 5)
        self.assertAlmostEqual(stats["within_mm_and_time"]["0.025"], 3 / 5)

    def test_shuffle_matches_sensor_counts_without_reuse(self):
        rng = np.random.default_rng(1)
        target = np.array([1, 1, 2, 3, 3, 3])
        other_keys = np.array([1, 1, 1, 2, 3, 3, 4])
        other_values = np.arange(7, dtype=float)[:, None]
        values, keys, missing = hp.shuffled(target, other_values, other_keys, rng)
        self.assertEqual(sorted(keys.tolist()), [1, 1, 2, 3, 3])
        self.assertEqual(missing, 1)               # sensor 3 had two hits for three
        self.assertEqual(len(np.unique(values)), len(values))
        np.testing.assert_array_equal(other_keys[values[:, 0].astype(int)], keys)

    def test_pileup_arm_shows_more_close_pairs_than_sim(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pool = raw_rows(rng, 40, SENSORS)          # small pool: lambda >> 1
            sim_dir, sample_dir = root / "sim", root / "samples"
            sim_dir.mkdir()
            events = {}
            for number in range(3):
                event = f"evt{number}"
                fresh = raw_rows(rng, 400, SENSORS)
                np.savez(sim_dir / f"{event}.npz",
                         **{c: fresh.astype(np.float32) for c in ("VBC", "OTEC")})
                pick = np.array([rng.choice(np.flatnonzero(
                    np.all(pool[:, 6:10] == s, axis=1))) for s in fresh[:, 6:10]])
                (sample_dir / "test" / event).mkdir(parents=True)
                for c in ("VBC", "OTEC"):
                    np.save(sample_dir / "test" / event / f"tabddpm_{c}_samples.npy",
                            as_generated(pool[pick]))
                events[event] = str(sample_dir)
            point = {"label": "p", "bx": 1.0,
                     "sim_hits": {e: str(sim_dir / f"{e}.npz") for e in events},
                     "arms": {"replay": {"pool_bx": 0.1, "lambda": 10.0, "samples": events}}}
            result = hp.check_point("VBC", point)
        arms = result["arms"]
        self.assertIn("sim_shuffled", arms)
        self.assertGreater(arms["replay"]["mean"]["exact_duplicate_fraction"], 0.5)
        self.assertEqual(arms["sim"]["mean"]["exact_duplicate_fraction"], 0.0)
        self.assertEqual(arms["replay"]["sim_same_events"]["events"], 3)


class TestDistributions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.keys = np.repeat(np.arange(50), 40)
        self.values = rng.normal(size=(len(self.keys), 5)) + self.keys[:, None]
        self.names = ("logE", "asinh_t", "x", "y")
        self.scales = np.ones(4)

    def test_identical_hits_have_zero_distance_and_unit_spread(self):
        result = hd.compare(self.values, self.keys, self.values, self.keys, self.names, self.scales)
        self.assertEqual(result["sensors"], 50)
        for name in self.names:
            self.assertAlmostEqual(result["local"][name], 0.0)
            self.assertAlmostEqual(result["spread"][name], 1.0)
        self.assertAlmostEqual(result["global"]["logE"], 0.0)

    def test_broadened_hits_show_wider_spread_and_distance(self):
        rng = np.random.default_rng(4)
        centre = self.keys[:, None].astype(float)
        broad = centre + 2 * (self.values - centre)
        shifted = rng.permutation(len(self.keys))   # sensor order is irrelevant
        result = hd.compare(broad[shifted], self.keys[shifted], self.values, self.keys,
                            self.names, self.scales)
        for name in self.names:
            self.assertAlmostEqual(result["spread"][name], 2.0, places=6)
            self.assertGreater(result["local"][name], 0.5)

    def test_sparse_sensors_are_skipped(self):
        keys = np.r_[self.keys, [99] * (hd.MIN_HITS - 1)]
        values = np.r_[self.values, np.zeros((hd.MIN_HITS - 1, 5))]
        result = hd.compare(values, keys, values, keys, self.names, self.scales)
        self.assertEqual(result["sensors"], 50)


class TestLayerUsage(unittest.TestCase):
    def test_used_hits_are_counted_once_per_layer(self):
        layer = lambda n: n << thu.LAYER_SHIFT | 1            # system 1
        cells = np.array([layer(0), layer(0), layer(2), layer(2), layer(2)], dtype=np.uint64)
        other = np.array([layer(1)], dtype=np.uint64)
        hit_collection = np.array([7, 7, 7, 9])
        hit_index = np.array([0, 2, 2, 0])                 # hit 2 used by two tracks
        usage = thu.layer_usage(hit_collection, hit_index, [("VBC", 7, cells), ("VEC", 9, other)])
        self.assertEqual(usage, {"VBC/0": [2, 1], "VBC/2": [3, 1], "VEC/1": [1, 1]})


class TestSpec(unittest.TestCase):
    def test_spec_lists_only_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            cmp_root = Path(temporary)
            study = cmp_root / "norm42_train_10pct"
            sim = study / "memorization_check" / "sim_hits_by_point" / "priority2_existing_low__n0010"
            sim.mkdir(parents=True)
            np.savez(sim / "e0.npz", VBC=np.zeros((1, 10)))
            samples = study / "occupancy_extension" / "priority2_existing_low" / "n0010" / "count_samples"
            (samples / "test" / "e0").mkdir(parents=True)
            for c in spec.COLLECTIONS:
                np.save(samples / "test" / "e0" / f"tabddpm_{c}_samples.npy", np.zeros((1, 9)))
            partial = study / "corpus_1pct" / "eval" / "n0010" / "count_samples" / "test" / "e0"
            partial.mkdir(parents=True)                # a half-sampled event is skipped
            np.save(partial / "tabddpm_VBC_samples.npy", np.zeros((1, 9)))
            reco = study / "occupancy_extension" / "priority2_fast_two_27pct" / "n0010"
            (reco / "events" / "e0" / "COUNT" / "unsplit_reco").mkdir(parents=True)
            (reco / "events" / "e0" / "COUNT" / "unsplit_reco" / "reco_output.edm4hep.root").write_text("x")
            (reco / "digi" / "e0" / "COUNT" / "digi").mkdir(parents=True)
            (reco / "digi" / "e0" / "COUNT" / "digi" / "digi_output.edm4hep.root").write_text("x")
            points = spec.layout(cmp_root)
            proximity = spec.proximity_spec(points)
            tracks = spec.track_spec(points)
        self.assertEqual([p["label"] for p in proximity["points"]], ["n0010"])
        arm = proximity["points"][0]["arms"]["count_10pct"]
        self.assertAlmostEqual(arm["lambda"], (10 / 1666) / (0.8 * 167 / 1666))
        self.assertEqual(list(proximity["points"][0]["arms"]), ["count_10pct"])
        self.assertEqual(len(tracks["entries"]), 1)
        self.assertEqual(tracks["entries"][0]["mode"], "unsplit")
        self.assertEqual(tracks["entries"][0]["arm"], "count_10pct")


if __name__ == "__main__":
    unittest.main()
