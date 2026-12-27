"""Unit tests for slope-preserving urban smoothing in flattown.py."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flattown


class FlatTownTest(unittest.TestCase):
    def test_flattens_building_mounds_on_flat_city(self):
        # Flat city at 10 m with 40 m-wide +4 m building mounds on a 512x512 z13 tile (~4.8 m/px).
        def tile_of(z, x, y):
            a = np.full((512, 512), 10.0, np.float32)
            yy, xx = np.ogrid[:512, :512]
            mound = np.exp(-((xx - 256) ** 2 + (yy - 256) ** 2) / (2 * 5.0 ** 2)) * 4.0
            return (a + mound).astype(np.float32)

        ft = flattown.FlatTown(tile_of, lambda z, x, y, la, lo: None)
        out = ft.smooth_cell(4785, 2381)
        # Peak mound (+4 m) should be reduced by more than half.
        self.assertLess(float(out.max() - 10.0), 1.8)
        self.assertGreater(float(out.min()), 9.9)

    def test_preserves_real_hillside_slope(self):
        # Steep hillside (~12% grade, ~600 m rise across 5 km) in a hilly city (e.g. Vorobyovy Gory / Sochi).
        def tile_of(z, x, y):
            # Continuous linear ramp across tiles in x: ~0.12 m/m * ~4.8 m/px ~= 0.58 m/px
            base = (x - 4785) * 512 * 0.58
            xx = np.arange(512, dtype=np.float32) * 0.58 + base
            a = np.broadcast_to(xx[None, :], (512, 512)).copy()
            # Add a local ridge feature on the slope
            yy = np.arange(512, dtype=np.float32)[:, None]
            ridge = np.exp(-((yy - 256.0) ** 2) / (2 * 12.0 ** 2)) * 6.0
            return (a + ridge).astype(np.float32)

        ft = flattown.FlatTown(tile_of, lambda z, x, y, la, lo: None)
        out = ft.smooth_cell(4785, 2381)
        raw = flattown.block_mean(tile_of(13, 4785, 2381), 512 // flattown.GRID)
        # Because macro slope > SLOPE_HI (0.085), flattening weight is ~0 -> ridge & slope preserved!
        self.assertLess(float(np.abs(out - raw).max()), 0.5)


if __name__ == "__main__":
    unittest.main()
