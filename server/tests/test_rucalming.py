"""Unit tests for RU concrete:plates slab joints and RU traffic calming gating."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calming
import geodesy


class RuCalmingAndPlatesTest(unittest.TestCase):
    def test_active_only_in_russia(self):
        fake_bounds = SimpleNamespace(at=lambda la, lo: "RU" if lo > 25 else "US")
        with mock.patch("countrybounds.bundled", return_value=fake_bounds):
            self.assertTrue(calming.active_for(geodesy.EnuFrame(59.94, 30.31)))
            self.assertFalse(calming.active_for(geodesy.EnuFrame(40.71, -74.00)))

    def test_concrete_plate_joints_generated_every_6m_and_applied(self):
        frame = geodesy.EnuFrame(59.94, 30.31)
        xy = np.array([[0.0, 0.0], [30.0, 0.0]])
        la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(2))
        part_ll = np.c_[lo, la]

        class FakeRoads(SimpleNamespace):
            def __len__(self):
                return 2
            def parts(self, i):
                return [[part_ll]]

        roads = FakeRoads(
            attrs={
                "osm_surface": np.array(["concrete:plates", "asphalt"], object),
                "bridge": np.array([False, False]),
                "tunnel": np.array([False, False]),
            }
        )
        with mock.patch("roads.ground_parts", side_effect=lambda r, i: [part_ll]):
            feats = calming.plate_joint_features(frame, roads, min_base=1.0)
        # 30 m road with 6 m slabs -> 5 joints (at 3, 9, 15, 21, 27 m)
        self.assertEqual(len(feats), 5)
        self.assertTrue(np.allclose(feats[:, 2], calming.PLATE_JOINT_DIP_M))

        # Verify calming.apply_plan actually dips the road z profile at the slab joints!
        plan = SimpleNamespace(
            xy=np.column_stack((np.linspace(0.0, 30.0, 16), np.zeros(16))),
            z=np.full(16, 10.0),
            bank=None,
            widen=None,
            cut=None,
        )
        taken = calming.apply_plan(plan, feats)
        self.assertEqual(taken, 5)
        self.assertLess(float(plan.z.min()), 10.0 - 0.015)
        self.assertAlmostEqual(float(plan.z.max()), 10.0, places=5)


if __name__ == "__main__":
    unittest.main()
