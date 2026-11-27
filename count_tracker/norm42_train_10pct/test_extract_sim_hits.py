#!/usr/bin/env python3
"""Unit tests for evaluation-event SIM hit extraction."""

import unittest

import numpy as np

import extract_sim_hits as esh


def cell_id(system, side, layer, module, sensor):
    return system | ((side & 3) << 5) | (layer << 7) | (module << 13) | (sensor << 24)


class TestExtractSimHits(unittest.TestCase):
    def test_rows_use_raw_layout_and_time_selection(self):
        ids = np.array([cell_id(1, 0, 2, 5, 1), cell_id(1, 0, 3, 6, 0)], dtype=np.uint64)
        rows = esh.hits_from_branches(
            ids, edep=[1e-5, 2e-5], x=[1.0, 2.0], y=[3.0, 4.0], z=[5.0, 6.0],
            time=[0.5, 2e7], system=1)
        self.assertEqual(rows.dtype, np.float32)
        np.testing.assert_array_equal(
            rows, np.array([[1e-5, 1, 3, 5, 0.5, 1, 0, 2, 5, 1]], dtype=np.float32))

    def test_signed_endcap_side_is_kept(self):
        ids = np.array([cell_id(3, -1, 1, 2, 0)], dtype=np.uint64)
        rows = esh.hits_from_branches(ids, [1e-5], [0.0], [0.0], [0.0], [0.0], system=3)
        self.assertEqual(rows[0, 6], -1)

    def test_condition_mismatch_is_rejected(self):
        rows = np.zeros((2, 10), dtype=np.float32)
        rows[:, 5] = 1
        rows[:, 9] = [0, 1]
        conditions = np.array([[1, 0, 0, 0, 0], [1, 0, 0, 0, 1]])
        esh.require_matching_conditions("VBC", rows, conditions)
        with self.assertRaises(ValueError):
            esh.require_matching_conditions("VBC", rows, conditions[[0, 0]])


if __name__ == "__main__":
    unittest.main()
