"""Unit tests for Russian granite embankments and retaining walls (ruembankments.py)."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geodesy
import mapgeom
import roadmesh
import ruembankments


def _make_line_features(frame, lines, classes, tags=None, levels=None, heights=None):
    """Minimal Features-like container for line geometries in ENU -> lon/lat."""
    rings = []
    boxes = []
    for xy in lines:
        xy = np.asarray(xy, np.float64)
        la, lo, _ = frame.enu_to_geodetic(xy[:, 0], xy[:, 1], np.zeros(len(xy)))
        rings.append(np.c_[lo, la])
        boxes.append([xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max()])
    n = len(lines)
    attrs = {"class": np.array(classes, object)}
    if tags is not None:
        attrs["tags"] = np.array(tags, object)
    if levels is not None:
        attrs["level"] = np.array(levels, np.float64)
    if heights is not None:
        attrs["height"] = np.array(heights, np.float64)

    class FakeFeats(SimpleNamespace):
        def __len__(self):
            return n
        def boxes(self, _frame):
            return np.asarray(boxes, np.float64)
        def parts(self, i):
            return [[rings[i]]]

    return FakeFeats(
        kind=np.full(n, mapgeom.LINE, np.int32),
        ids=np.array([f"f{i}" for i in range(n)], object),
        attrs=attrs,
    )


class RuEmbankmentsTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(59.944, 30.307)  # Strelka Vasilievskogo Ostrova
        self.box = (-128.0, -128.0, 128.0, 128.0)

    def test_non_ru_country_returns_empty(self):
        feats = _make_line_features(self.frame, [[[0, 0], [50, 0]]], ["retaining_wall"])
        elev = lambda la, lo: np.full(np.shape(la), 2.0)
        self.assertEqual(
            ruembankments.walls(self.frame, lambda k: feats, self.box, elev, country="US"),
            [],
        )

    def test_waterfront_granite_embankment_and_mesh_build(self):
        # Embankment along y=0 (x=0..40): north (y>0) is land at z=3.5m sloping to 1.0m at y=0,
        # south (y<0) is Neva water at z=0.0m.
        wall_line = [[0.0, 0.0], [40.0, 0.0]]
        water_poly = [[-10.0, -2.0], [50.0, -2.0], [50.0, -30.0], [-10.0, -30.0], [-10.0, -2.0]]
        infra = _make_line_features(self.frame, [wall_line], ["retaining_wall"], tags=['{"barrier":"retaining_wall"}'])
        water = _make_line_features(self.frame, [water_poly], ["river"])

        def elev(la, lo):
            x, y, _ = self.frame.geodetic_to_enu(la, lo, np.zeros(len(la)))
            return np.where(y >= 4.0, 3.5, np.where(y >= 0.0, 1.0 + 0.625 * y, 0.0))

        got = ruembankments.walls(
            self.frame, lambda k: infra, self.box, elev,
            water_fn=lambda k: water, country="RU",
        )
        # Should produce parapet wall + flush granite promenade shelf because DEM sloped 2.5m behind wall.
        self.assertEqual(len(got), 2)
        parapet, shelf = got
        self.assertTrue(parapet["all_stone"])
        self.assertGreater(float(parapet["top"].mean()), 4.0)   # ~3.5 + 0.88
        self.assertLess(float(parapet["foot"].mean()), -2.0)    # plunges well below water
        # Toward vector must point south (toward water, y < 0).
        self.assertLess(float(parapet["toward"][:, 1].mean()), -0.9)
        # Flush shelf sits at land height (~3.5m).
        self.assertAlmostEqual(float(shelf["top"].mean()), 3.5, delta=0.2)

        # Must bake cleanly through roadmesh.tunnel with 100% stone material (index 2, no soil index 4).
        mesh = roadmesh.tunnel([], (0.0, 0.0, 0.0), got)
        self.assertIsNotNone(mesh)
        pos, tris, uvs, mats, tri_mat = mesh
        self.assertGreater(len(tris), 0)
        self.assertTrue(np.isfinite(pos).all())
        self.assertTrue(np.all(tri_mat == 2), "granite embankment must use 100% stone material (no grass strip)")

    def test_dry_flat_retaining_wall_without_height_is_skipped(self):
        infra = _make_line_features(self.frame, [[[0, 0], [30, 0]]], ["retaining_wall"])
        flat_elev = lambda la, lo: np.full(np.shape(la), 5.0)
        got = ruembankments.walls(self.frame, lambda k: infra, self.box, flat_elev, country="RU")
        self.assertEqual(got, [])

    def test_dry_stepped_retaining_wall_is_built(self):
        infra = _make_line_features(self.frame, [[[0, 0], [30, 0]]], ["retaining_wall"])
        def step_elev(la, lo):
            x, y, _ = self.frame.geodetic_to_enu(la, lo, np.zeros(len(la)))
            return np.where(y >= 0.0, 6.0, 4.0)
        got = ruembankments.walls(self.frame, lambda k: infra, self.box, step_elev, country="RU")
        self.assertEqual(len(got), 1)
        self.assertGreater(float(got[0]["top"].mean()), 6.2)
        self.assertLess(float(got[0]["foot"].mean()), 3.5)


if __name__ == "__main__":
    unittest.main()
