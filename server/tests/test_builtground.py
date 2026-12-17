"""builtground.py: the ground photo round buildings painted from their footprints (BeamNG.Earth-RU): which footprints
count, the apron, the courtyards (small ones paved, a block garden not), the photo's greenery kept, the shadow."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import builtground  # noqa: E402


def feats_of(rings, classes=None, under=None):
    """A minimal buildings Features stand-in: one polygon per ring of (lon, lat)."""
    rings = [np.asarray(r, np.float64) for r in rings]
    attrs = {}
    if classes is not None:
        attrs["class"] = np.array(classes, dtype=object)
    if under is not None:
        attrs["is_underground"] = np.array(under)
    return SimpleNamespace(kind=np.full(len(rings), 3, np.uint8), attrs=attrs, parts=lambda i: [[rings[i]]],
                           __len__=lambda: len(rings))


class Feats(SimpleNamespace):
    def __len__(self):
        return len(self.kind)


def block(n, walls, w=6):
    """A footprint mask n x n with a closed ring of buildings walls px from the edge, w px deep."""
    m = np.zeros((n, n), bool)
    a, b = walls, n - walls
    m[a:a + w, a:b] = m[b - w:b, a:b] = m[a:b, a:a + w] = m[a:b, b - w:b] = True
    return m


class PadsTest(unittest.TestCase):
    def test_standing_buildings_only(self):
        sq = [(30.0, 60.0), (30.001, 60.0), (30.001, 60.001), (30.0, 60.001)]
        f = feats_of([sq, sq, sq], classes=["apartments", "carport", "roof"], under=[False, False, False])
        f = Feats(**vars(f))
        pads = builtground.building_pads([f])
        self.assertEqual(len(pads), 1)
        lat, lon = pads[0]
        self.assertAlmostEqual(float(lat[0]), 60.0)
        self.assertAlmostEqual(float(lon[1]), 30.001)
        f2 = Feats(**vars(feats_of([sq], under=[True])))
        self.assertEqual(builtground.building_pads([f2]), [])
        self.assertEqual(builtground.building_pads([None]), [])


class MaskTest(unittest.TestCase):
    def test_dilate_and_enclosed(self):
        m = np.zeros((9, 9), bool)
        m[4, 4] = True
        self.assertEqual(int(builtground.dilate(m, 1).sum()), 5)
        ring = block(20, 2, 2)
        inside = builtground.enclosed(ring)
        self.assertTrue(inside[10, 10])
        self.assertFalse(inside[0, 0])
        self.assertFalse(inside[3, 10])             # (the ring itself is not enclosed ground)

    def test_small_parts(self):
        m = np.zeros((10, 10), bool)
        m[0:2, 0:2] = True                          # 4 px
        m[5:10, 5:10] = True                        # 25 px
        out = builtground.small_parts(m, 10)
        self.assertTrue(out[0:2, 0:2].all())
        self.assertFalse(out[5:10, 5:10].any())

    def test_small_courtyard_paved_large_garden_not(self):
        px = 0.5
        small = block(120, 20, 12)                  # a 40 m block, its well courtyard 28 m across (~780 m2)
        paved, _ = builtground.masks(small, px)
        self.assertGreater(float(paved[60, 60]), 0.9)
        self.assertLess(float(paved[5, 5]), 0.1)    # outside the block: the photo's
        big = block(400, 20, 12)                    # 180 m: its garden is far larger than YARD_MAX_M2
        paved, _ = builtground.masks(big, px)
        self.assertLess(float(paved[200, 200]), 0.1)
        self.assertGreater(float(paved[20 + 12 + 2, 200]), 0.9)     # its apron is paved

    def test_greenery_kept(self):
        px = 0.5
        m = block(120, 20, 12)
        green = np.zeros_like(m)
        green[50:70, 50:70] = True                  # a lawn in the yard
        paved, _ = builtground.masks(m, px, green)
        self.assertLess(float(paved[60, 60]), 0.1)
        self.assertGreater(float(paved[38, 38]), 0.9)

    def test_shadow_at_the_walls(self):
        m = np.zeros((100, 100), bool)
        m[40:60, 40:60] = True
        _, shadow = builtground.masks(m, 0.5)
        self.assertLess(float(shadow[50, 61]), 0.95)                # right outside a wall: darker
        self.assertAlmostEqual(float(shadow[50, 95]), 1.0, places=3)     # far off: as it was
        self.assertAlmostEqual(float(shadow[50, 50]), 1.0, places=3)     # under the building: untouched


class PhotoIntegrationTest(unittest.TestCase):
    def test_completed_far_photo_keeps_building_ground(self):
        """The native far-photo writer still paints the fork's aprons and courtyards."""
        import geodesy
        import imagery
        import surface

        frame = geodesy.EnuFrame(60.0, 30.0)
        e = np.array([-10.0, 10.0, 10.0, -10.0])
        n = np.array([-10.0, -10.0, 10.0, 10.0])
        lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(4))
        building = Feats(**vars(feats_of([np.c_[lon, lat]], classes=["apartments"])))
        surf = SimpleNamespace(roads=lambda *a: ([], True), buildings=lambda *a: [building])
        rgb = np.full((64, 64, 3), (170, 160, 145), np.uint8)
        with mock.patch.object(builtground, "ON", True), tempfile.TemporaryDirectory() as d:
            expected = builtground.photo_built(rgb, frame, -32.0, -32.0, 64.0, [building])
            self.assertTrue(np.any(expected != rgb), "the building must change the ground photo")
            layers = surface.square_paint_layers(frame, -32.0, -32.0, 64.0, 64, 64, surf)
            np.testing.assert_array_equal(layers.paint(rgb), expected)
            canvas = imagery.fast._ef.PhotoCanvas(64, 0)
            canvas.fill((170, 160, 145), imagery.POLAR_RGB, None)
            photo = imagery.FarPhoto(canvas, None)
            path = Path(d) / "building.dds"
            size = photo.write(str(path), None, True, paint=layers)
            self.assertEqual(size, path.stat().st_size)
            self.assertEqual(path.read_bytes(), imagery.encode_dds(expected, True))


class LandVectorPaintTest(unittest.TestCase):
    def test_land_kind_classification(self):
        self.assertEqual(builtground._land_kind("park", "", None), "lawn")
        self.assertEqual(builtground._land_kind("grass", "", None), "lawn")
        self.assertEqual(builtground._land_kind("playground", "", None), "playground")
        self.assertEqual(builtground._land_kind("pitch", "", '{"sport":"soccer"}'), "pitch")
        self.assertEqual(builtground._land_kind("pitch", "", '{"sport":"basketball"}'), "court")
        self.assertEqual(builtground._land_kind("beach", "", None), "sand")
        self.assertEqual(builtground._land_kind("garages", "", None), "industrial")
        self.assertEqual(builtground._land_kind("wood", "forest", None), "forest")
        self.assertIsNone(builtground._land_kind("residential", "", None))

    def test_photo_land_paints_park_and_playground_and_protects_courtyard(self):
        import geodesy
        frame = geodesy.EnuFrame(60.0, 30.0)
        e = np.array([-16.0, 16.0, 16.0, -16.0])
        n = np.array([-16.0, -16.0, 16.0, 16.0])
        lat, lon, _ = frame.enu_to_geodetic(e, n, np.zeros(4))
        park = Feats(**vars(feats_of([np.c_[lon, lat]], classes=["park"])))
        rgb = np.full((64, 64, 3), (120, 115, 110), np.uint8)
        with mock.patch.object(builtground, "ON", True):
            out, keep = builtground.photo_land(rgb, frame, -32.0, -32.0, 64.0, [park])
            self.assertIsNotNone(keep)
            self.assertTrue(keep[32, 32])
            self.assertFalse(keep[2, 2])
            # Inside the park should become noticeably greener than outside.
            inside_g = float(out[32, 32, 1]) - float(out[32, 32, 0])
            outside_g = float(out[2, 2, 1]) - float(out[2, 2, 0])
            self.assertGreater(inside_g, outside_g + 5.0)

    def test_world_grain_is_seamless_across_tiles(self):
        # Two adjacent 64 m tiles at 64 px (1 m/px): right half of tile 1 overlaps shifted tile 2 seamlessly.
        a = builtground._world_grain_strip(0.0, 0.0, 64.0, 64, 64, 0, 64, 4.0)
        b = builtground._world_grain_strip(32.0, 0.0, 64.0, 64, 64, 0, 64, 4.0)
        np.testing.assert_allclose(a[:, 32:], b[:, :32], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
