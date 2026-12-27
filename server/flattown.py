"""WORK IN PROGRESS, A STOPGAP: dense towns' ground smoothed where the only elevation is a coarse surface model
(BeamNG.Earth-RU).

Where Mapterhorn has no lidar it is Copernicus GLO-30, a 30 m surface model. dem.py's ground filter (dsmground) takes
the buildings out of it, but in a town built up wall to wall what is left is still their trace: plateaus, mounds a few
metres high over a few hundred metres and pits by the water, on streets that are flat in reality (a flat old town's
main street read 3 m to 11 m over 300 m). Here the ground of the dense town (ESA WorldCover's built-up share round a
pixel, Gaussian DENSE_SIGMA_M, from DENSE_LO to DENSE_HI) is replaced by Mapterhorn's ground smoothed over SMOOTH_M,
the water left out of the smoothing and kept as it was (the canals and their banks).

The cost: real relief narrower than ~3 x SMOOTH_M goes in the dense parts of a hilly town too, and the town is less
recognisable. A stopgap until a better ground for dense towns exists (a town's own lidar or survey data); limited to
the places with no lidar in Mapterhorn (dem.Dem.coarse_at), off with BNE_FLAT_TOWN=0.

The smoothing is made per LEVEL_Z tile from the 3 x 3 tiles round it (smooth_cell), so neighbouring tiles agree at
their edges; a near tile (z15) samples it bilinearly. Pure given the tiles and the land cover.
"""
import math
import os
import threading
from collections import OrderedDict

import numpy as np

ON = os.environ.get("BNE_FLAT_TOWN", "1") != "0"
VERSION = 3                     # raise with every change to what it makes (dem.py's mirror key carries it)
LEVEL_Z = 13                    # the smoothing's tiles (~2.4 km at 60 N)
GRID = 256                      # their grid (px a side): ~9.5 m at 60 N
SMOOTH_M = 48.0                 # Gaussian sigma of urban building-mound smoothing (m)
HILL_SIGMA_M = 90.0             # scale (m) at which real hill slopes are measured
SLOPE_LO, SLOPE_HI = 0.035, 0.085  # macro terrain grade (m/m) where flattening tapers from 1 to 0
DENSE_SIGMA_M = 50.0
DENSE_LO, DENSE_HI = 0.45, 0.75
WATER_CLASS = 80                # ESA WorldCover permanent water
WATER_KEEP_M = 15.0             # water and this far round it keep their heights
BUILT_CLASS = 50
CELLS_KEPT = 32


def gauss(a, sigma):
    """Separable Gaussian blur (edges held). Pure."""
    import arcticdem
    return arcticdem.gauss(a, sigma)


def norm_smooth(values, weight, sigma):
    """Normalised convolution: values where weight > 0 blurred over sigma px, the weights' share filling the rest."""
    import arcticdem
    w = weight.astype(np.float32)
    num, den = arcticdem._gauss_pair(values * w, w, sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-4, num / np.maximum(den, 1e-6), values).astype(np.float32)


def block_mean(a, f):
    h, w = a.shape
    return a[:h - h % f, :w - w % f].reshape(h // f, f, w // f, f).mean(axis=(1, 3))


class FlatTown:
    """tile_of(z, x, y) -> Mapterhorn's ground tile (512²); classes(z, x, y, lat, lon) -> WorldCover classes at the
    points (uint8), or None where it has none."""

    def __init__(self, tile_of, classes):
        self.tile_of, self.classes = tile_of, classes
        self._cells = OrderedDict()
        self._lock = threading.Lock()

    def clear_memory(self):
        """Drop the smoothed cells kept (Dem.clear_memory)."""
        with self._lock:
            self._cells.clear()

    def smooth_cell(self, cx, cy):
        """The smoothed ground of LEVEL_Z tile (cx, cy) on a GRID² grid (row 0 north), from its 3 x 3 neighbourhood."""
        key = (cx, cy)
        with self._lock:
            if key in self._cells:
                self._cells.move_to_end(key)
                return self._cells[key]
        import arcticdem
        n = 2 ** LEVEL_Z
        f = 512 // GRID
        rows = []
        for dy in (-1, 0, 1):
            row = []
            for dx in (-1, 0, 1):
                yy = min(max(cy + dy, 0), n - 1)
                row.append(block_mean(np.asarray(self.tile_of(LEVEL_Z, (cx + dx) % n, yy), np.float32), f))
            rows.append(np.concatenate(row, axis=1))
        h = np.concatenate(rows, axis=0)                    # 3 GRID a side
        lat, lon = arcticdem.tile_lat_lon(LEVEL_Z, cx, cy, GRID, GRID)
        cls = self.classes(LEVEL_Z, cx, cy, lat, lon)
        land = np.ones(h.shape, bool) if cls is None else (cls != WATER_CLASS) & (cls != 0)
        land &= h != 0.0                                    # (not the sea)
        px = arcticdem.pixel_m(LEVEL_Z, cy, GRID)
        land_f = land.astype(np.float32)
        sm = norm_smooth(h, land_f, SMOOTH_M / px)
        # Preserve real hills (Vorobyovy Gory, Nizhny Novgorod, Sochi, Pulkovo):
        # measure macro terrain grade and taper urban flattening off on steep slopes.
        macro = norm_smooth(h, land_f, HILL_SIGMA_M / px)
        gy, gx = np.gradient(macro, px)
        slope = np.hypot(gx, gy)
        flat_w = np.clip((SLOPE_HI - slope) / (SLOPE_HI - SLOPE_LO), 0.0, 1.0).astype(np.float32)
        blended = h * (1.0 - flat_w) + sm * flat_w
        out = blended[GRID:2 * GRID, GRID:2 * GRID].astype(np.float32)
        with self._lock:
            self._cells[key] = out
            while len(self._cells) > CELLS_KEPT:
                self._cells.popitem(last=False)
        return out

    def sample(self, z, x, y, size=512):
        """The smoothed ground on tile (z, x, y)'s pixels (z >= LEVEL_Z), bilinear between the grid's cells."""
        f = 2 ** (z - LEVEL_Z)
        cx, cy = x // f, y // f
        g = self.smooth_cell(cx, cy)
        nb = {}

        def cell(ix, iy):           # (the grid continued into the neighbouring cells at the edges)
            k = (ix // GRID, iy // GRID)
            if k not in nb:
                nb[k] = self.smooth_cell(cx + k[0], cy + k[1]) if k != (0, 0) else g
            return nb[k][iy % GRID, ix % GRID]
        i = (np.arange(size) + 0.5) / size
        gx = ((x - cx * f) + i) / f * GRID - 0.5
        gy = ((y - cy * f) + i) / f * GRID - 0.5
        x0, y0 = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
        fx, fy = (gx - x0).astype(np.float32), (gy - y0).astype(np.float32)
        xs = sorted(set(x0.tolist()) | set((x0 + 1).tolist()))
        ys = sorted(set(y0.tolist()) | set((y0 + 1).tolist()))
        sub = np.array([[cell(ix, iy) for ix in xs] for iy in ys], np.float32)
        xi = np.searchsorted(xs, x0)
        yi = np.searchsorted(ys, y0)
        top = sub[yi][:, xi] * (1 - fx)[None, :] + sub[yi][:, xi + 1] * fx[None, :]
        bot = sub[yi + 1][:, xi] * (1 - fx)[None, :] + sub[yi + 1][:, xi + 1] * fx[None, :]
        return (top * (1 - fy)[:, None] + bot * fy[:, None]).astype(np.float32)

    def apply(self, z, x, y, a, built, water, margin=0):
        """Tile (z, x, y)'s heights a with the dense town's ground smoothed. built, water: bool grids of the tile's
        pixels (WorldCover) with margin pixels of its neighbours' round them (the weights are made across the tile's
        edges, so neighbouring tiles agree there), or None. Pure given the inputs and the cells."""
        if built is None or not built.any():
            return a
        import arcticdem
        px = arcticdem.pixel_m(z, y)
        bd = gauss(built.astype(np.float32), DENSE_SIGMA_M / px)
        w = np.clip((bd - DENSE_LO) / (DENSE_HI - DENSE_LO), 0.0, 1.0)
        if water is not None and water.any():
            near = arcticdem.grow(water, WATER_KEEP_M / px)
            w = w * ~near
            w = gauss(w.astype(np.float32), 4.0 / px)       # (no edge round the water)
        if margin:
            w = w[margin:-margin, margin:-margin]
        if not (w > 1e-3).any():
            return a
        s = self.sample(z, x, y, a.shape[0])
        out = a * (1.0 - w) + s * w
        out[a == 0.0] = 0.0                                 # (the sea stays the sea)
        return out.astype(np.float32)
