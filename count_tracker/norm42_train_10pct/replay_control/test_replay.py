#!/usr/bin/env python3
"""Unit tests for the training-pool replay control."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "occupancy_extension"))

import plan_task  # noqa: E402
import prepare_replay as pr  # noqa: E402
import replay_sampler as rs  # noqa: E402
from test_memorization_check import as_generated, raw_rows  # noqa: E402


SENSORS = np.array([[0, 0, m, s] for m in range(3) for s in range(2)])


def pool_rows(rng, n=600):
    return raw_rows(rng, n, SENSORS)


def conditions_for(sensors):
    return np.column_stack([np.ones(len(sensors), dtype=np.int64), sensors])


class TestReplayRows(unittest.TestCase):
    def test_exact_replay_copies_same_sensor_training_hits(self):
        rng = np.random.default_rng(6)
        rows = pool_rows(rng)
        pool = rs.TrainingPool(rows)
        wanted = SENSORS[rng.integers(len(SENSORS), size=200)]
        wanted[:3] = [0, 0, 9, 0]                       # sensor without training hits
        samples, unfilled, _ = rs.replay_rows("VBC", pool, conditions_for(wanted),
                                           np.random.default_rng(1))
        self.assertEqual(len(samples), 197)
        np.testing.assert_array_equal(unfilled, conditions_for(wanted[:3]))
        np.testing.assert_array_equal(samples[:, 5:9], wanted[3:])
        reference = as_generated(rows).astype(np.float32)
        for sample in samples:
            match = np.all(np.isclose(reference, sample, rtol=1e-6, atol=1e-6), axis=1)
            self.assertTrue(match.any())

    def test_draws_are_deterministic_per_event_and_collection(self):
        pool = rs.TrainingPool(pool_rows(np.random.default_rng(7)))
        conditions = conditions_for(SENSORS[[0, 1, 2, 3] * 20])
        def draw(event, short):
            return rs.replay_rows(short, pool, conditions,
                                  rs.event_rng(5, event, short, "exact"))[0]
        np.testing.assert_array_equal(draw("e0", "VBC"), draw("e0", "VBC"))
        self.assertFalse(np.array_equal(draw("e0", "VBC"), draw("e1", "VBC")))

    def test_jitter_stays_on_tilted_planar_sensors(self):
        rng = np.random.default_rng(8)
        n = 1200
        rows = np.zeros((n, 10))
        sensor = rng.integers(4, size=n)
        normal_angle = 0.3 + sensor * np.pi / 2 + 0.2      # tilted planes
        normal = np.column_stack([np.cos(normal_angle), np.sin(normal_angle)])
        tangent = np.column_stack([-normal[:, 1], normal[:, 0]])
        u = rng.uniform(-6, 6, n)
        xy = 30 * normal + u[:, None] * tangent
        rows[:, 0] = rng.uniform(1e-6, 1e-4, n)
        rows[:, 1:3] = xy
        rows[:, 3] = rng.uniform(-60, 60, n)
        rows[:, 4] = rng.normal(1, 0.1, n)
        rows[:, 5], rows[:, 8] = 1, sensor
        pool = rs.TrainingPool(rows, neighbours=rs.NEIGHBOURS)
        conditions = conditions_for(np.column_stack(
            [np.zeros(4000), np.zeros(4000), rng.integers(4, size=4000), np.zeros(4000)]
        ).astype(np.int64))
        widths = {"logE": 0.1, "asinh_t": 0.05, "x": 0.5, "y": 0.5, "z": 2.0}
        samples, _, stats = rs.replay_rows("VBC", pool, conditions,
                                           np.random.default_rng(2), widths)
        x = samples[:, 2].astype(np.float64) * np.cos(samples[:, 3])
        y = samples[:, 2].astype(np.float64) * np.sin(samples[:, 3])
        angle = 0.3 + samples[:, 7] * np.pi / 2 + 0.2
        distance = x * np.cos(angle) + y * np.sin(angle)
        np.testing.assert_allclose(distance, 30, atol=1e-4)    # still on the plane
        exact = rs.replay_rows("VBC", pool, conditions, np.random.default_rng(2))[0]
        self.assertGreater(np.std(samples[:, 4] - exact[:, 4]), 0.5)
        self.assertEqual(stats["kept_training_position"], 0)

    def test_jitter_moves_towards_a_same_sensor_neighbour(self):
        rng = np.random.default_rng(10)
        rows = pool_rows(rng, 300)
        pool = rs.TrainingPool(rows, neighbours=3)
        pick = rng.integers(len(pool.rows), size=200)
        widths = {"x": 0.3, "y": 0.3, "z": 1.0}
        x, y, z, _ = rs.jitter_positions(pool, pick, np.random.default_rng(4), widths, True)
        moved = np.column_stack([x, y, z])
        for row, point in zip(pick, moved):
            source = pool.rows[row, 1:4]
            hits = []
            for partner in pool.neighbours[row]:
                self.assertEqual(pool.keys[partner], pool.keys[row])
                direction = pool.rows[partner, 1:4] - source
                f = np.dot(point - source, direction) / np.dot(direction, direction)
                hits.append(0 <= f <= 1 + 1e-12
                            and np.allclose(source + f * direction, point, atol=1e-9))
            self.assertTrue(any(hits))

    def test_lone_hit_keeps_its_position(self):
        rows = pool_rows(np.random.default_rng(11), 50)
        rows[0, 6:10] = [0, 0, 7, 0]
        pool = rs.TrainingPool(rows, neighbours=3)
        lone = int(np.flatnonzero(pool.rows[:, 8] == 7)[0])
        x, y, z, stats = rs.jitter_positions(
            pool, np.array([lone]), np.random.default_rng(0),
            {"x": 1.0, "y": 1.0, "z": 1.0}, True)
        np.testing.assert_array_equal([x[0], y[0], z[0]], pool.rows[lone, 1:4])
        self.assertEqual(stats["kept_training_position"], 1)

    def test_jitter_widths_invert_the_median_absolute_delta(self):
        report = {"feature_scales": {"logE": 2.0, "x": 4.0},
                  "arms": {"generated": {"median_abs_feature_delta": {"logE": 0.5, "x": 0.25}}}}
        widths = rs.jitter_widths(report)
        self.assertAlmostEqual(widths["logE"], 1.0 / rs.MEDIAN_ABS_NORMAL)
        self.assertAlmostEqual(widths["x"], 1.0 / rs.MEDIAN_ABS_NORMAL)


class TestFullPool(unittest.TestCase):
    def test_all_rows_pool_uses_every_data_row(self):
        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "raw").mkdir()
            rows = pool_rows(rng, 50).astype(np.float32)
            np.save(root / "raw" / "VBC_data.npy", rows)
            reuse = root / "reuse"
            (reuse / "n0010" / "conditions").mkdir(parents=True)
            (reuse / "n0010" / "sources.json").write_text("{}")
            (reuse / "plan.json").write_text(json.dumps({"points": [{
                "tag": "n0010", "sim_source_point": "/sim/n0010", "reconstruction": "unsplit",
                "files_per_polarity": 10, "fraction_of_full_bx_reference": 10 / 1666,
                "events": [], "training_overlap": []}]}))
            plan = pr.prepare(root / "replay", "exact", [reuse / "plan.json"],
                              pool_data_root=root / "raw")
            self.assertEqual(plan["pool"], str((root / "raw").resolve()))
            np.testing.assert_array_equal(rs.training_rows("VBC", root / "replay" / "pool"), rows)


class TestEndToEnd(unittest.TestCase):
    def test_replay_writes_count_layout_and_plan_runs_downstream(self):
        rng = np.random.default_rng(9)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "raw"
            raw.mkdir()
            provenance = {}
            for short in rs.COLLECTIONS:
                rows = pool_rows(rng, 300).astype(np.float32)
                if short not in rs.BARRELS:
                    rows[:, 6] = rng.choice([-1, 1], size=len(rows))
                np.save(raw / f"{short}_data.npy", rows)
                provenance[short] = root / "datasets" / short / "provenance"
                provenance[short].mkdir(parents=True)
                np.save(provenance[short] / "train_full_row_index.npy", np.arange(240))
            (root / "datasets" / "dataset_manifest.json").write_text(
                json.dumps({"data_root": str(raw)}))

            # One reuse plan point and one fresh 10% cohort sharing condition stores.
            reuse = root / "reuse"
            fresh = root / "fresh_first5"
            for point, event in ((reuse / "n0010", "evt0"), (fresh / "n0167", "fresh0")):
                directory = point / "conditions" / "test" / event
                directory.mkdir(parents=True)
                for short in rs.COLLECTIONS:
                    data = np.load(raw / f"{short}_data.npy")
                    np.save(directory / f"{short}_conditions.npy",
                            data[:50, 5:10].astype(np.int64))
                (point / "sources.json").write_text(json.dumps({
                    "n_files_per_polarity": 10 if "reuse" in str(point) else 167,
                    "events": [{"event_id": event, "split": "test", "sources": {}}]}))
            (reuse / "plan.json").write_text(json.dumps({"points": [{
                "tag": "n0010", "sim_source_point": "/sim/n0010",
                "reconstruction": "unsplit", "files_per_polarity": 10,
                "fraction_of_full_bx_reference": 10 / 1666,
                "events": [{"event_id": "evt0", "split": "test"}],
                "training_overlap": {"events": []}}]}))
            (fresh / "scan.json").write_text(json.dumps({
                "cohort": "train10pct_occupancy_first5", "points": [{
                    "tag": "n0167", "files_per_polarity": 167,
                    "fraction_of_full_bx_reference": 167 / 1666}]}))

            replay_root = root / "replay"
            plan = pr.prepare(replay_root, "exact", [reuse / "plan.json"], [fresh])
            self.assertEqual([p["tag"] for p in plan["points"]], ["n0010", "n0167_first5"])
            self.assertEqual(plan["points"][1]["reconstruction"], "five-region")
            self.assertEqual(plan["points"][1]["sim_source_point"], str((fresh / "n0167").resolve()))
            written = json.loads((replay_root / "plan.json").read_text())
            self.assertEqual(len(plan_task.tasks(written, "event")), 2)
            self.assertEqual(len(plan_task.tasks(written, "region")), 5)
            with self.assertRaises(FileExistsError):
                pr.prepare(replay_root, "exact", [reuse / "plan.json"])

            point = replay_root / "n0167_first5"
            rs.replay(root / "datasets", point / "conditions", "test",
                      point / "count_samples", "exact", 3)
            event = point / "count_samples" / "test" / "fresh0"
            for short in rs.COLLECTIONS:
                samples = np.load(event / f"tabddpm_{short}_samples.npy")
                self.assertEqual(samples.shape, (50, 9))
                self.assertEqual(samples.dtype, np.float32)
            manifest = json.loads((event / "replay.json").read_text())
            self.assertEqual(manifest["mode"], "exact")
            self.assertEqual(sum(c["filled"] for c in manifest["collections"]), 300)
            before = (event / "tabddpm_VBC_samples.npy").read_bytes()
            rs.replay(root / "datasets", point / "conditions", "test",
                      point / "count_samples", "exact", 3)
            self.assertEqual((event / "tabddpm_VBC_samples.npy").read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
