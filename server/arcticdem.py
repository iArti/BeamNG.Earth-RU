"""The Arctic's 2 m elevation: PGC's ArcticDEM v4.1 mosaic, made into ground for the near terrain (BeamNG.Earth-RU).

Why: north of 60 N outside the national lidar areas Mapterhorn is Copernicus GLO-30: 30 m pixels of a surface model,
forests and all. The
ArcticDEM mosaic covers all land north of 60 N at 2 m, from stereo satellite imagery (Maxar), so the shape of the
ground (ditches, embankments, river banks, rock outcrops, hills under 30 m) is there - but it is a surface model too.

Data (CC BY 4.0, cite: Porter et al. 2023, ArcticDEM Version 4.1 Mosaics, doi:10.7910/DVN/3VDC4W; acknowledge PGC and
NSF): Cloud-Optimised GeoTIFFs on AWS (s3://pgc-opendata-dems, us-west-2), 50 x 50 km each (25100 px of 2 m: 100 m of
overlap all round), EPSG:3413 (WGS 84 / NSIDC Sea Ice Polar Stereographic North: true scale at 70 N, central meridian
45 W), float32 metres above the WGS84 *ellipsoid*, nodata -9999, 512 px tiles, overviews down to 128 m. A file is named
<row>_<col>_<subrow>_<subcol> (file_of: 100 km supertiles from the grid's origin, two by two 50 km tiles each); the
ones that exist are listed in arcticdem_index.json.gz (tools/build_arcticdem_index.py, from PGC's 2m_dem_tiles.vrt).

From surface to ground (tile()):

1. the mosaic read on dem.py's tile grid (bilinear, the overview as fine as the tile's pixels; like hrdem.py);
2. ellipsoidal heights to EGM2008 (Mapterhorn's datum): the geoid height N from gravity.py's EGM2008 model where its
   coefficients are on disk (earthd's real gravity downloads them), on the corners of a z10 grid (N changes by
   centimetres over its ~10-20 km); without them, the median offset to the tile's Mapterhorn heights over open ground;
3. the ground only where the mosaic sees it (seen(), ground()): open land (no trees by ESA WorldCover, or by Meta /
   WRI's canopy height with BNE_ARCTIC_CHM, smoothed to the stereo model's scale), in built-up areas only its lowest
   points (within LOW_M of the minimum over LOW_WINDOW_M: streets and yards, not roofs), and nowhere the surface stands
   RAISED_M over Mapterhorn's ground (large buildings, stands of trees the land cover misses). Under trees and
   buildings the ground is interpolated from the open ground around (normalised convolution over FILL_SIGMAS_M), and
   past its reach it is Mapterhorn's shape moved to the open ground's level. Never above the surface; the stereo
   model's speckle smoothed over SMOOTH_M. (Subtracting a canopy model from the surface does not work: the stereo
   surface does not reach the crowns' tops, and every stand became a pit several metres deep.)
4. checked against Mapterhorn's tile: pixels more than MAX_DIFF_M off it are dropped (the stereo models' blunders over
   water and in shadow), and the sea (Mapterhorn's exact 0) stays the sea.

dem.py blends the result into its z15 tiles with a feathered edge (hrdem.feather), as for HRDEM, and moves its
z12-z14 tiles to the same level (sparse_ground). A build waits at most WAIT_S for the mosaic's bytes it lacks, then
keeps Mapterhorn's heights while the fetch goes on for the next build of the place (_from_disk);
tools/precache_arcticdem.py fetches an area ahead.

    a = ArcticDem(dem_cache_dir, fetcher)
    got = a.tile(z, x, y, base)   # None, or (heights float32 [512, 512] above EGM2008, valid bool [512, 512])
"""
import gzip
import json
import logging
import math
import os
import threading
from collections import OrderedDict

import numpy as np

import cog as cogmod
import dmath
import dnp
import netfetch
import rangeread

log = logging.getLogger("earthd.arcticdem")

SOURCE = "arcticdem"                    # the data credits' id (credits.py) and the block cache's folder
# What ground() makes: raise it with every change to its output. dem.py's decoded mirror and the road plans kept
# across runs (revisit.switches_key) are keyed by it, so nothing built on an older ground is read back.
GROUND_VERSION = 12         # 3: distant tiles moved to its level; 2: the seen ground filled (1: canopy subtracted)
RELEASE = "v4.1-2m"
BASE = "https://pgc-opendata-dems.s3.us-west-2.amazonaws.com/arcticdem/mosaics/v4.1/"
FILE_URL = BASE + "2m/{folder}/{name}_2m_v4.1_dem.tif"
HOST = "pgc-opendata-dems.s3.us-west-2.amazonaws.com"
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arcticdem_index.json.gz")
ATTRIBUTION = ("ArcticDEM v4.1 mosaic, Polar Geospatial Center (University of Minnesota), NSF awards 1043681, "
               "1559691, 1542736, 1810976, 2129685; CC BY 4.0")
MIN_LAT = 59.8                  # tiles wholly south of this are not asked (the mosaic stops at 60 N, with a margin)
SUPER_M = 100000.0              # supertile size (m)
SUB_M = 50000.0                 # file size without its overlap (m)
ORIGIN = 41                     # the supertile index of x (or y) = 0
NODATA_LIMIT = -1000.0
TILE = 512                      # dem.py's tile size
LATTICE_M = 2.0                 # the mosaic's pixel: finer tile pixels are not read finer
# The ground is read from the 4 m overview: the stereo model's own detail is ~4-8 m (its matching windows), and the
# full 2 m level is four times the download and the decoding of a first visit, in every process making the tile
READ_PX_M = 4.0
MAX_LEVEL = 6                   # 2 m * 2^6 = 128 m: the coarsest overview
COGS_KEPT = 16                  # open mosaic files' headers kept (per process)
TILE_CACHE_BYTES = 8 * 1024 * 1024     # decoded mosaic blocks kept (per process: ~20 server processes, memory-bound)
CORNERS_FILE = "arcticdem_geoid_z10.json"   # the geoid's corners computed (beside EGM2008)
GEOID_Z = 10                    # the geoid height's grid (its corners evaluated, bilinear between)
CANOPY_Z = 14                   # canopy and land cover are read per z14 cell (maprasters' unit)
# The stereo DSM is a smooth sheet over the crowns (its matching windows: ~5-10 m), the canopy model a sharp 1.2 m
# raster with the gaps between the trees in it: smoothed to the DSM's scale before it says what is open.
CANOPY_SMOOTH_M = 6.0           # Gaussian sigma (m)
CANOPY_CHM = os.environ.get("BNE_ARCTIC_CHM", "0") == "1"     # Meta / WRI's canopy model instead of WorldCover's trees
FOREST_CLASSES = (10, 95)       # WorldCover: tree cover, mangroves
FOREST_PROXY_M = 15.0           # the canopy a WorldCover forest pixel stands for
OPEN_CANOPY_M = 1.0            # smoothed canopy under this: open ground, the mosaic's heights are the ground's
OPEN_EDGE_M = 4.0               # the open ground's edge (m) blended softly into the filled ground
BUILT_CLASS = 50                # ESA WorldCover "built-up"
BUILT_GROW_M = 20.0             # the built-up mask grown by this (WorldCover's 10 m pixels miss a building's edge)
LOW_WINDOW_M = 30.0             # in built-up areas only the ground within LOW_M of the lowest over this window ...
LOW_M = 1.0                     # ... counts as seen (streets and yards between houses, not their roofs)
RAISED_M = 3.0                  # the surface this far over Mapterhorn's ground (lined up) is an object, not ground
RAISED_GROW_M = 4.0             # ... and so is the ground this close to it (its walls' slope in the stereo model)
# the fill's scales (m), finest first: no wider than a tile's margin sees (3 sigma within MARGIN px at z15's 1.2 m), so
# neighbouring tiles fill alike at their edges; past their reach Mapterhorn's shape at the level offset (level_offset)
FILL_SIGMAS_M = (8.0, 24.0, 48.0)
FILL_SUPPORT = 0.08             # a scale serves a pixel when this share of its neighbourhood is open ground
SMOOTH_M = 2.0                  # the stereo model's speckle (m, Gaussian sigma) smoothed out of the result
# The mosaic's ground is moved to Mapterhorn's level, measured on LEVEL_Z cells (level_offset), so it can be left out
# anywhere (the dense town, a first visit before its bytes are in) without a step; Mapterhorn's distant tiles stay.
LEVEL_Z = 13
# In the dense town the stereo model has no streets (a street between blocks is a few of its pixels wide and reads at
# the roofs' height: hills along a main street): its weight falls from 1 to 0 as the built-up share round a pixel
# (Gaussian, DENSE_SIGMA_M) goes from DENSE_LO to DENSE_HI
DENSE_SIGMA_M = 60.0
DENSE_LO, DENSE_HI = 0.45, 0.75
MAX_DIFF_M = 50.0               # a pixel this far from Mapterhorn's height is a blunder
MARGIN = 128                     # px of the neighbouring tiles each tile is made with (cut after)
WARM_WORKERS = 4                # fetches of the mosaic at a time (per process)
# How long a build waits for the mosaic's bytes it lacks before it keeps Mapterhorn's heights (the fetch goes on).
WAIT_S = float(os.environ.get("BNE_ARCTIC_WAIT_S", "15"))
WARM_QUEUE = 64                 # tiles waiting for theirs at most (more: asked again by a later build)
TILE_LAYERS = 24                # tiles' canopy / built-up grids kept (two layers x 9 neighbours = 18 minimum)
WC_TILES = 24                   # tiles' uint8 WorldCover grids kept (256 KB each = 6 MB max; shared by canopy & built)
CELL_RASTERS = 9               # z14 canopy / land-cover rasters kept (the nine tiles round one read the same few)
# The distant tiles (z12-z14) keep Mapterhorn's shape but are moved to the mosaic's ground level (sparse_ground; dem.py
# _shift_to); otherwise the near terrain lies several metres below them, with a step where they meet
BIAS_PX = 64                    # the grid the overview is read on ...
BIAS_M = 32.0                   # ... from the overview with pixels this size
OPEN_CLASSES = (20, 30, 40, 60, 90, 100)    # WorldCover: shrubs, grass, crops, bare, wetland, moss: the surface is ground
MIN_OPEN_PX = 2000              # the median geoid offset needs this many open pixels


# --- EPSG:3413 (polar stereographic, north pole, true scale at 70 N, WGS84) ------------------------------------
_A = 6378137.0
_F = 1 / 298.257223563
_E = math.sqrt(_F * (2 - _F))
_LAT_TS = math.radians(70.0)
_LON0 = math.radians(-45.0)


def _t(phi):
    s = dnp.sin(phi)
    return dnp.tan(np.pi / 4 - phi / 2) / dnp.power((1 - _E * s) / (1 + _E * s), _E / 2)


_MC = dmath.cos(_LAT_TS) / math.sqrt(1 - (_E * dmath.sin(_LAT_TS)) * (_E * dmath.sin(_LAT_TS)))
_TC = float(_t(_LAT_TS))


def polar_xy(lat, lon):
    """EPSG:3413 easting / northing (m) of WGS84 lat / lon (degrees; arrays). Snyder (1987) eq. 21-33, 21-34, 21-35
    with the true-scale latitude's m_c / t_c (the pole is (0, 0); x grows towards 45 E, y towards 135 E)."""
    phi = np.radians(np.asarray(lat, np.float64))
    lam = np.radians(np.asarray(lon, np.float64))
    rho = _A * _MC * _t(phi) / _TC
    return rho * dnp.sin(lam - _LON0), -rho * dnp.cos(lam - _LON0)


def file_of(x, y):
    """The mosaic file ("rr_cc_s_s") whose 50 km square holds EPSG:3413 point (x, y)."""
    cx, cy = math.floor(x / SUPER_M), math.floor(y / SUPER_M)
    sx = int((x - cx * SUPER_M) // SUB_M) + 1
    sy = int((y - cy * SUPER_M) // SUB_M) + 1
    return f"{cy + ORIGIN:02d}_{cx + ORIGIN:02d}_{sy}_{sx}"


def file_url(name):
    return FILE_URL.format(folder=name[:5], name=name)


_index = {"files": None, "loaded": False}
_index_lock = threading.Lock()


def index():
    """The set of mosaic files that exist, or None when the list is missing (then every file is asked)."""
    with _index_lock:
        if not _index["loaded"]:
            _index["loaded"] = True
            try:
                with gzip.open(INDEX_PATH, "rt", encoding="ascii") as f:
                    _index["files"] = frozenset(json.load(f)["files"])
            except (OSError, ValueError, KeyError) as e:
                log.warning("ArcticDEM index %s: %s (every file is asked)", INDEX_PATH, e)
        return _index["files"]


def tile_lat_lon(z, x, y, size=TILE, margin=0):
    """Pixel-centre lat / lon grids of Web-Mercator tile (z, x, y) (row 0 north), [size, size], or with margin pixels
    of its neighbours all round [size + 2 margin, size + 2 margin]."""
    n = 2 ** z
    i = (np.arange(-margin, size + margin) + 0.5) / size
    e = size + 2 * margin
    lon = (x + i) / n * 360.0 - 180.0
    lat = np.degrees(dnp.arctan(dnp.sinh(np.pi * (1 - 2 * (y + i) / n))))
    return np.broadcast_to(lat[:, None], (e, e)), np.broadcast_to(lon[None, :], (e, e))


def covers(z, x, y):
    """Whether tile (z, x, y) reaches north of MIN_LAT (the only place the mosaic is asked)."""
    n = 2 ** z
    north = math.degrees(dmath.atan(dmath.sinh(math.pi * (1 - 2 * y / n))))
    return north > MIN_LAT


def pixel_m(z, y, size=TILE):
    """Ground size (m) of a pixel of tile row y at zoom z (at its centre latitude)."""
    n = 2 ** z
    lat = dmath.atan(dmath.sinh(math.pi * (1 - 2 * (y + 0.5) / n)))
    return 40075016.686 * dmath.cos(lat) / n / size


GAUSS_DIRECT_SIGMA = 4.0       # px: wider blurs are made on a grid shrunk to keep the kernel this wide


try:
    from scipy.ndimage import distance_transform_cdt as _cdt
except ImportError:
    _cdt = None


def _upsample_bilinear(small, h, w, f):
    """Enlarge block-downsampled array small back to (h, w) with bilinear interpolation."""
    hh, ww = small.shape
    yy = (np.arange(h) + 0.5) / f - 0.5
    xx = (np.arange(w) + 0.5) / f - 0.5
    y0 = np.clip(np.floor(yy).astype(np.int64), 0, hh - 1)
    x0 = np.clip(np.floor(xx).astype(np.int64), 0, ww - 1)
    y1, x1 = np.minimum(y0 + 1, hh - 1), np.minimum(x0 + 1, ww - 1)
    fy = np.clip(yy - y0, 0.0, 1.0).astype(np.float32)[:, None]
    fx = np.clip(xx - x0, 0.0, 1.0).astype(np.float32)[None, :]
    s0, s1 = small[y0], small[y1]
    top = s0[:, x0] * (1.0 - fx) + s0[:, x1] * fx
    bot = s1[:, x0] * (1.0 - fx) + s1[:, x1] * fx
    return (top * (1.0 - fy) + bot * fy).astype(np.float32)


def gauss(a, sigma):
    """A separable Gaussian blur (edges held). Pure numpy. A wide one (sigma over GAUSS_DIRECT_SIGMA pixels) is made on
    the array shrunk by block means and enlarged back (bilinear): done directly, the fill's 216 m on 0.6 m pixels is a
    kernel of thousands of taps in Python loops, about a minute a tile."""
    if sigma < 0.3:
        return np.asarray(a, np.float32)
    if sigma > GAUSS_DIRECT_SIGMA:
        a = np.asarray(a, np.float32)
        f = int(sigma // GAUSS_DIRECT_SIGMA)
        h, w = a.shape
        hh, ww = -(-h // f), -(-w // f)
        p = np.pad(a, ((0, hh * f - h), (0, ww * f - w)), mode="edge")
        small = p.reshape(hh, f, ww, f).mean(axis=(1, 3))
        small = _gauss_direct(small, sigma / f)
        return _upsample_bilinear(small, h, w, f)
    return _gauss_direct(a, sigma)


def _gauss_pair(a, b, sigma):
    """Blur two same-shape arrays with the same sigma, sharing kernel and upsample coordinates."""
    if sigma < 0.3:
        return np.asarray(a, np.float32), np.asarray(b, np.float32)
    if sigma > GAUSS_DIRECT_SIGMA:
        a = np.asarray(a, np.float32)
        b = np.asarray(b, np.float32)
        f = int(sigma // GAUSS_DIRECT_SIGMA)
        h, w = a.shape
        hh, ww = -(-h // f), -(-w // f)
        pad_spec = ((0, hh * f - h), (0, ww * f - w))
        sa = np.pad(a, pad_spec, mode="edge").reshape(hh, f, ww, f).mean(axis=(1, 3))
        sb = np.pad(b, pad_spec, mode="edge").reshape(hh, f, ww, f).mean(axis=(1, 3))
        sig_s = sigma / f
        sa = _gauss_direct(sa, sig_s)
        sb = _gauss_direct(sb, sig_s)
        yy = (np.arange(h) + 0.5) / f - 0.5
        xx = (np.arange(w) + 0.5) / f - 0.5
        y0 = np.clip(np.floor(yy).astype(np.int64), 0, hh - 1)
        x0 = np.clip(np.floor(xx).astype(np.int64), 0, ww - 1)
        y1, x1 = np.minimum(y0 + 1, hh - 1), np.minimum(x0 + 1, ww - 1)
        fy = np.clip(yy - y0, 0.0, 1.0).astype(np.float32)[:, None]
        fx = np.clip(xx - x0, 0.0, 1.0).astype(np.float32)[None, :]
        om_fx, om_fy = 1.0 - fx, 1.0 - fy
        out = []
        for small in (sa, sb):
            s0, s1 = small[y0], small[y1]
            top = s0[:, x0] * om_fx + s0[:, x1] * fx
            bot = s1[:, x0] * om_fx + s1[:, x1] * fx
            out.append((top * om_fy + bot * fy).astype(np.float32))
        return out[0], out[1]
    return _gauss_direct(a, sigma), _gauss_direct(b, sigma)


def _gauss_direct(a, sigma):
    if sigma < 0.3:
        return np.asarray(a, np.float32)
    r = max(1, int(round(3 * sigma)))
    k = dnp.exp(-0.5 * dnp.sq(np.arange(-r, r + 1) / sigma))
    k = (k / k.sum()).astype(np.float32)
    a = np.asarray(a, np.float32)
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    b = np.zeros_like(a)
    for i in range(2 * r + 1):
        b += k[i] * p[i:i + a.shape[0]]
    p = np.pad(b, ((0, 0), (r, r)), mode="edge")
    out = np.zeros_like(a)
    for i in range(2 * r + 1):
        out += k[i] * p[:, i:i + a.shape[1]]
    return out


def grow(mask, px):
    """mask dilated by px pixels (4-neighbour steps). Pure."""
    k = max(0, int(px))
    if k == 0 or not mask.any():
        return mask.copy()
    if k > 1 and _cdt is not None:
        return _cdt(~mask, metric="taxicab") <= k
    h, w = mask.shape
    buf = np.zeros((h + 2, w + 2), bool)
    m = mask.copy()
    for _ in range(k):
        buf[1:-1, 1:-1] = m
        m |= buf[:-2, 1:-1]
        m |= buf[2:, 1:-1]
        m |= buf[1:-1, :-2]
        m |= buf[1:-1, 2:]
    return m


def resample_block(a, size):
    """A square array to size x size: block means when larger by a whole factor, nearest pixels when smaller."""
    n = a.shape[0]
    if n == size:
        return a.astype(np.float32)
    if n > size and n % size == 0:
        f = n // size
        return a.astype(np.float32).reshape(size, f, size, f).mean(axis=(1, 3))
    idx = (np.arange(size) * n // size).astype(np.int64)
    return a[np.ix_(idx, idx)].astype(np.float32)


def _min_filter_1d(a, r):
    """Exact 1D sliding-window minimum of width 2*r+1 along axis 1 (edges held) via Van Herk / Gil-Werman."""
    n = a.shape[1]
    W = 2 * r + 1
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    L = p.shape[1]
    rem = (-L) % W
    if rem:
        p = np.pad(p, ((0, 0), (0, rem)), mode="constant", constant_values=np.inf)
    nb = p.shape[1] // W
    blocks = p.reshape(a.shape[0], nb, W)
    prefix = np.minimum.accumulate(blocks, axis=2).reshape(a.shape[0], nb * W)
    suffix = np.minimum.accumulate(blocks[:, :, ::-1], axis=2)[:, :, ::-1].reshape(a.shape[0], nb * W)
    return np.minimum(suffix[:, :n], prefix[:, W - 1:W - 1 + n])


def min_filter(a, w):
    """The minimum over a w x w window (w odd; edges held). Separable, pure numpy (O(1) passes via Van Herk)."""
    r = max(0, int(w) // 2)
    if r == 0:
        return a.astype(np.float32)
    out = np.asarray(a, np.float32)
    out = _min_filter_1d(out, r)
    out = _min_filter_1d(out.T, r).T
    return np.ascontiguousarray(out, np.float32)


def seen(h, canopy, built, ok, px_m, base=None, off=None):
    """Where the mosaic's surface is the ground: open land, in built-up areas only its low points, and nowhere it
    stands RAISED_M over base (Mapterhorn's tile: GLO-30 with its buildings and small stands already taken out,
    dsmground) once the two are lined up (the median offset over the rest). The last is what takes out a building wider
    than LOW_WINDOW_M, whose flat roof is its own low point and open land too: a large shopping centre otherwise
    stands as a hill as high as its roof. Pure."""
    s = ok & (canopy < OPEN_CANOPY_M)
    if built is not None and built.any():
        near = grow(built, BUILT_GROW_M / px_m)
        w = max(3, int(round(LOW_WINDOW_M / px_m)) | 1)
        low = (h - min_filter(np.where(ok, h, np.inf).astype(np.float32), w)) < LOW_M
        s &= ~near | low
    if base is not None and s.any():
        d = h - base
        if off is None:             # (the level offset where known: the same on both sides of a tile's edge)
            off = np.float32(np.median(d[s]))
        raised = ok & ((d - off) > RAISED_M)
        if raised.any():
            s &= ~grow(raised, RAISED_GROW_M / px_m)
    return s


def ground(h, canopy, built, ok, base, px_m, off=None):
    """The ground under surface h (above EGM2008): h itself where it is seen (seen()), elsewhere filled from the seen
    ground around (normalised convolution, the finest of FILL_SIGMAS_M with FILL_SUPPORT), past its reach base moved
    to the seen ground's level (off: the level offset on h's pixels, level_offset; None: the seen ground's median
    offset); never above h; the speckle smoothed. Pure."""
    s = seen(h, canopy, built, ok, px_m, base, off)
    if not s.any():
        return None
    sv = np.where(s, h, 0.0).astype(np.float32)
    sw = s.astype(np.float32)
    if off is None:
        off = np.float32(np.median((h - base)[s]))
    fill = (base + off).astype(np.float32)                      # past every scale's reach: Mapterhorn's shape
    # coarse to fine, each scale blended over the coarser ones by its support (a hard switch between scales leaves a
    # step: a seam line through a forest)
    out = fill.copy()
    for sm in reversed(FILL_SIGMAS_M):
        sig = sm / max(px_m, 0.1)
        den, num = _gauss_pair(sw, sv, sig)
        w = np.clip(den / (2.0 * FILL_SUPPORT), 0.0, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            est = np.where(den > 1e-6, num / np.maximum(den, 1e-6), out)
        out = (out * (1.0 - w) + est * w).astype(np.float32)
    # the seen ground as it is, its edge soft
    k = np.clip(gauss(sw, OPEN_EDGE_M / max(px_m, 0.1) / 2.0) * 2.0 - 1.0, 0.0, 1.0) * s
    g = h * k + out * (1.0 - k)
    g = np.minimum(np.where(ok, g, out), np.where(ok, h, np.inf))       # the ground is never above the surface
    return gauss(g, SMOOTH_M / max(px_m, 0.1)).astype(np.float32)


class Geoid:
    """EGM2008 geoid heights from gravity.py's model (its coefficients on disk under gravity_dir; nothing is downloaded
    here), on the corners of a z10 grid. The corners computed are kept in CORNERS_FILE beside the coefficients, shared by
    every process, and the model (~120 MB of coefficients a process) is loaded only to compute corners that are not
    there yet, and let go right after. tile() is None while there is no model and the corners are missing."""

    def __init__(self, gravity_dir):
        self.dir = gravity_dir
        self._corners = None
        self._no_model = False
        self._lock = threading.Lock()

    def _path(self):
        return os.path.join(self.dir, CORNERS_FILE)

    def _load(self):
        if self._corners is None:
            self._corners = {}
            try:
                with open(self._path(), encoding="ascii") as f:
                    for k, v in json.load(f).items():
                        cx, cy = k.split(",")
                        self._corners[(int(cx), int(cy))] = float(v)
            except (OSError, ValueError):
                pass
        return self._corners

    def _compute(self, missing):
        """The missing corners from the model (loaded here, dropped after), merged into the shared file. False when
        there is no model."""
        if self._no_model:
            return False
        try:
            import gravity
            if not gravity.egm2008_cached(self.dir):
                log.info("ArcticDEM: no EGM2008 coefficients in %s: geoid from Mapterhorn offsets", self.dir)
                self._no_model = True
                return False
            model = gravity.load_egm2008(cache_dir=self.dir, log=log.debug)
        except Exception as e:                  # (a damaged file, no native module): the fallback
            log.warning("ArcticDEM: EGM2008: %s: %s", type(e).__name__, e)
            self._no_model = True
            return False
        n = 2 ** GEOID_Z
        for cx, cy in missing:
            lat = math.degrees(dmath.atan(dmath.sinh(math.pi * (1 - 2 * cy / n))))
            lon = cx / n * 360.0 - 180.0
            self._corners[(cx, cy)] = float(model.field(lat, lon, 0.0).geoid)
        del model
        try:                                    # (merged with what other processes wrote meanwhile)
            path = self._path()
            have = {}
            try:
                with open(path, encoding="ascii") as f:
                    have = json.load(f)
            except (OSError, ValueError):
                pass
            have.update({f"{cx},{cy}": round(v, 4) for (cx, cy), v in self._corners.items()})
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="ascii") as f:
                json.dump(have, f, separators=(",", ":"))
            os.replace(tmp, path)
        except OSError as e:
            log.debug("ArcticDEM: geoid corners not saved: %s", e)
        return True

    def tile(self, z, x, y, size=TILE):
        """N (m) on tile (z, x, y)'s pixels, or None without a model."""
        f = 2.0 ** (GEOID_Z - z)
        i = (np.arange(size) + 0.5) / size
        gx, gy = (x + i) * f, (y + i) * f           # the pixels in z10 tile units
        x0, y0 = int(math.floor(gx.min())), int(math.floor(gy.min()))
        x1, y1 = int(math.floor(gx.max())) + 1, int(math.floor(gy.max())) + 1
        keys = [(cx % (2 ** GEOID_Z), cy) for cy in range(y0, y1 + 1) for cx in range(x0, x1 + 1)]
        with self._lock:
            corners = self._load()
            missing = [k for k in keys if k not in corners]
            if missing and not self._compute(missing):
                return None
            c = np.array([corners[k] for k in keys], np.float64).reshape(y1 - y0 + 1, x1 - x0 + 1)
        u, v = gx - x0, gy - y0
        iu, iv = np.clip(np.floor(u).astype(np.int64), 0, c.shape[1] - 2), np.clip(np.floor(v).astype(np.int64), 0,
                                                                                 c.shape[0] - 2)
        fu, fv = u - iu, v - iv
        top = c[iv][:, iu] * (1 - fu)[None, :] + c[iv][:, iu + 1] * fu[None, :]
        bot = c[iv + 1][:, iu] * (1 - fu)[None, :] + c[iv + 1][:, iu + 1] * fu[None, :]
        return (top * (1 - fv)[:, None] + bot * fv[:, None]).astype(np.float32)


class NotCached(netfetch.Deferred):
    """The mosaic's bytes a tile needs are not on disk yet (they are being fetched in the background)."""


class _DiskOnly:
    """A fetcher that never fetches: the mosaic's reads in the build path come from the disk or raise NotCached (PGC's
    bucket in Oregon can answer at 0.05-0.25 MB/s from Europe: a first visit waited minutes for the ground)."""

    def __init__(self, real):
        self._real = real

    def get(self, url, *a, **k):
        raise NotCached(f"{url}: not on disk yet", url=url, host=HOST)

    def __getattr__(self, name):
        return getattr(self._real, name)


class ArcticDem:
    """dem_cache_dir: dem.py's cache folder (<cache>/dem): the mosaic's blocks go under it, the canopy and land cover
    under <cache>/mapdata/raw (shared with the map data), EGM2008 is read from <cache>/gravity."""

    def __init__(self, dem_cache_dir, fetcher, rasters=None, geoid=None):
        self.cache_dir, self.fetcher = dem_cache_dir, fetcher
        root = os.path.dirname(os.path.abspath(dem_cache_dir))
        self._rasters = rasters
        self._raw_dir = os.path.join(root, "mapdata", "raw")
        self.geoid = geoid if geoid is not None else Geoid(os.path.join(root, "gravity"))
        self._cogs = OrderedDict()          # (name, level, disk only) -> Cog, or None
        self._disk = _DiskOnly(fetcher)     # the build path's reads: from the disk only (NotCached otherwise)
        self._warming = {}                  # tile key -> the Future fetching its mosaic bytes
        self._warm_pool = None
        self._lock = threading.Lock()
        self._tiles = cogmod.TileCache(TILE_CACHE_BYTES)
        self._cell_rasters = OrderedDict()
        self._tile_layers = OrderedDict()
        self._wc_tiles = OrderedDict()      # (z, x, y) -> uint8 WorldCover [TILE, TILE] or None (shared by canopy & built)
        self._offsets = {}                  # LEVEL_Z cell -> the mosaic's open ground less Mapterhorn's (m), or None
        self.stats = {"tiles": 0, "empty": 0, "geoid:egm2008": 0, "geoid:offset": 0, "dropped_px": 0}

    # --- the mosaic -------------------------------------------------------------------------------
    def rasters(self):
        if self._rasters is None:
            import maprasters
            with self._lock:
                if self._rasters is None:
                    self._rasters = maprasters.Rasters(self._raw_dir, self.fetcher)
        return self._rasters

    def clear_memory(self):
        """Drop the decoded blocks and the kept rasters (Dem.clear_memory: budget's shed under memory pressure)."""
        with self._tiles._lock:
            self._tiles._d.clear()
            self._tiles.bytes = 0
        with self._lock:
            self._cell_rasters.clear()
            self._tile_layers.clear()
            self._wc_tiles.clear()

    def _cog(self, name, level, disk=False):
        key = (name, level, disk)
        with self._lock:
            if key in self._cogs:
                self._cogs.move_to_end(key)
                return self._cogs[key]
        remote = rangeread.RemoteFile(file_url(name), None, os.path.join(self.cache_dir, SOURCE, RELEASE, name),
                                      self._disk if disk else self.fetcher)
        try:
            c = cogmod.Cog(remote, "demand", level=level, tiles=self._tiles)
            if c.epsg not in (None, 3413) or c.sx is None:
                raise cogmod.CogError(f"ArcticDEM {name}: unexpected georeferencing (EPSG {c.epsg})")
        except rangeread.Missing:
            c = None
        except cogmod.CogError as e:
            if level > 0 and "no overview" in str(e):
                c = None
            else:
                raise
        with self._lock:
            self._cogs[key] = c
            while len(self._cogs) > COGS_KEPT:
                self._cogs.popitem(last=False)
        return c

    def surface(self, z, x, y, size=TILE, min_px=LATTICE_M, margin=0, disk=False):
        """The mosaic's heights (above the ellipsoid) and their validity on tile (z, x, y), or None where it has
        nothing. Network failures raise netfetch.FetchError."""
        if not covers(z, x, y):
            return None
        lat, lon = tile_lat_lon(z, x, y, size, margin)
        px, py = polar_xy(lat, lon)
        want = max(0, min(MAX_LEVEL, int(math.floor(dmath.log2(max(pixel_m(z, y, size), min_px) / LATTICE_M)))))
        out = np.zeros(lat.shape, np.float32)
        ok = np.zeros(lat.shape, bool)
        cx = np.floor(px / SUB_M).astype(np.int64)
        cy = np.floor(py / SUB_M).astype(np.int64)
        known = index()
        for code in np.unique((cx + 4096) * 8192 + (cy + 4096)):
            qx, qy = int(code) // 8192 - 4096, int(code) % 8192 - 4096
            m = (cx == qx) & (cy == qy)
            name = file_of((qx + 0.5) * SUB_M, (qy + 0.5) * SUB_M)
            if known is not None and name not in known:
                continue
            c = None
            level = want
            while level >= 0:
                c = self._cog(name, level, disk)
                if c is not None or level == 0:
                    break
                level -= 1
            if c is None:
                continue
            col, row = c.pixel_of(px[m], py[m])
            col, row = col - 0.5, row - 0.5
            c0, r0 = int(math.floor(col.min())) - 1, int(math.floor(row.min())) - 1
            c1, r1 = int(math.floor(col.max())) + 3, int(math.floor(row.max())) + 3
            win = c.read_window(c0, r0, c1 - c0, r1 - r0).astype(np.float32)
            bad = ~np.isfinite(win) | (win < NODATA_LIMIT)
            if c.nodata is not None:
                bad |= win == np.float32(c.nodata)
            if bad.all():
                continue
            u, v = col - c0, row - r0
            u0, v0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
            fu, fv = (u - u0).astype(np.float32), (v - v0).astype(np.float32)
            a00, a01 = win[v0, u0], win[v0, u0 + 1]
            a10, a11 = win[v0 + 1, u0], win[v0 + 1, u0 + 1]
            good = ~(bad[v0, u0] | bad[v0, u0 + 1] | bad[v0 + 1, u0] | bad[v0 + 1, u0 + 1])
            h = (a00 * (1 - fu) + a01 * fu) * (1 - fv) + (a10 * (1 - fu) + a11 * fu) * fv
            out[m] = np.where(good, h, 0.0)
            ok[m] = good
        if not ok.any():
            return None
        return out, ok

    # --- the ground -------------------------------------------------------------------------------
    def _cells(self, z, x, y):
        """The z14 cell over tile (z >= 14) and the tile's place in it: (cell, sub-tiles per side, col, row)."""
        import mapcells
        s = z - CANOPY_Z
        return mapcells.CellKey(CANOPY_Z, x >> s, y >> s), 1 << s, x - ((x >> s) << s), y - ((y >> s) << s)

    def _cell_raster(self, kind, cell):
        """The cell's canopy / land-cover Raster (maprasters), kept for the neighbouring tiles that read it too."""
        key = (kind, cell)
        with self._lock:
            if key in self._cell_rasters:
                self._cell_rasters.move_to_end(key)
                return self._cell_rasters[key]
        r = getattr(self.rasters(), kind)(cell)
        with self._lock:
            self._cell_rasters[key] = r
            while len(self._cell_rasters) > CELL_RASTERS:
                self._cell_rasters.popitem(last=False)
        return r

    def _around(self, fn, z, x, y, margin):
        """fn's tile (z, x, y) with margin pixels of its neighbours' all round (theirs, from fn), or None when none of
        the nine has any. fn(z, x, y) -> [TILE, TILE] array or None (zeros)."""
        if margin == 0:
            return fn(z, x, y)
        n = 2 ** z
        e = TILE + 2 * margin
        out = np.zeros((e, e), np.float32)
        any_ = False
        # Copy only the needed margin strip/corner from each neighbour instead of concatenating a 1536x1536 array.
        spans = ((-1, slice(TILE - margin, TILE), slice(0, margin)),
                 (0, slice(0, TILE), slice(margin, margin + TILE)),
                 (1, slice(0, margin), slice(margin + TILE, e)))
        for dy, sy, ty in spans:
            yy = y + dy
            if not (0 <= yy < n):
                continue
            for dx, sx, tx in spans:
                a = fn(z, (x + dx) % n, yy)
                if a is not None:
                    any_ = True
                    out[ty, tx] = a[sy, sx]
        return out if any_ else None

    def _per_tile(self, kind, fn, z, x, y):
        """fn(z, x, y), kept for the neighbouring tiles that read it too (each tile is made with its eight neighbours'
        margins: nine reads of each before)."""
        key = (kind, z, x, y)
        with self._lock:
            if key in self._tile_layers:
                self._tile_layers.move_to_end(key)
                return self._tile_layers[key]
        got = fn(z, x, y)
        with self._lock:
            self._tile_layers[key] = got
            while len(self._tile_layers) > TILE_LAYERS:
                self._tile_layers.popitem(last=False)
        return got

    def _wc_tile(self, z, x, y, size=TILE):
        """ESA WorldCover classes (uint8) on tile (z, x, y)'s pixels, or None where empty. Sampled once and shared
        between canopy() and built()."""
        if size == TILE:
            key = (z, x, y)
            with self._lock:
                if key in self._wc_tiles:
                    self._wc_tiles.move_to_end(key)
                    return self._wc_tiles[key]
        cell = self._cells(z, x, y)[0]
        r = self._cell_raster("worldcover", cell)
        lat, lon = tile_lat_lon(z, x, y, size)
        cls = r.sample(lon, lat)
        got = None if not cls.any() else cls
        if size == TILE:
            with self._lock:
                self._wc_tiles[key] = got
                while len(self._wc_tiles) > WC_TILES:
                    self._wc_tiles.popitem(last=False)
        return got

    def canopy(self, z, x, y, size=TILE):
        """Canopy height (m, float32) on the tile's pixels (0 where none or no data), or None where no CHM file
        exists. z >= CANOPY_Z."""
        if CANOPY_CHM and size == TILE:
            return self._per_tile("canopy", lambda *k: self._canopy_chm(*k), z, x, y)
        return self._canopy(z, x, y, size)

    def _canopy(self, z, x, y, size=TILE):
        if not CANOPY_CHM:
            # ESA WorldCover's tree cover as a canopy: FOREST_PROXY_M where it says trees (its 10 m pixels; the files
            # the land cover reads anyway: 0.06 s a tile against 12 s for the canopy model's 1.2 m on a first visit,
            # which has no overviews to read coarser); a lone clump it misses stands over Mapterhorn's ground and is
            # taken out as raised (seen)
            cls = self._wc_tile(z, x, y, size)
            if cls is None:
                return None
            return np.where((cls == 10) | (cls == 95), FOREST_PROXY_M, 0.0).astype(np.float32)
        return self._canopy_chm(z, x, y, size)

    def _canopy_chm(self, z, x, y, size=TILE):
        cell, k, i, j = self._cells(z, x, y)
        r = self._cell_raster("canopy", cell)
        if r is None:
            return None
        n = r.data.shape[0] // k
        block = r.data[j * n:(j + 1) * n, i * n:(i + 1) * n]
        block = np.where(block == r.nodata, 0, block)
        return resample_block(block, size)

    def built(self, z, x, y, size=TILE):
        """ESA WorldCover's built-up class on the tile's pixels (bool), or None where it has no data."""
        return self._built(z, x, y, size)

    def _built(self, z, x, y, size=TILE):
        cls = self._wc_tile(z, x, y, size)
        if cls is None:
            return None
        return cls == BUILT_CLASS

    def _built_float(self, z, x, y):
        b = self.built(z, x, y)
        return None if b is None else b.astype(np.float32)

    def tile(self, z, x, y, base, base_of=None, base_near=None):
        """Ground heights on tile (z >= CANOPY_Z) and their validity, or None where the mosaic has nothing (or, with
        base_of, where it cannot be lined up). base: the tile's Mapterhorn heights (the datum fallback, the blunder
        check, the sea, the dense town's ground). base_of(z, x, y): Mapterhorn's tiles, for the level (level_offset):
        the ground is moved to Mapterhorn's level, so it meets its tiles without a step wherever the mosaic is left out.
        base_near(z, x, y): the neighbouring tiles' heights as base is (the margins round it: an edge held there made
        each tile's fill differ at its edge). Network failures raise netfetch.FetchError: the caller keeps its own
        heights."""
        if z < CANOPY_Z:
            raise ValueError("ArcticDEM ground is made for tiles of z14 and deeper")
        # everything on the tile with MARGIN pixels of its neighbours round it (the fill and the smoothing see across
        # its edges, so neighbouring tiles agree there: each tile alone left a line along every tile edge), cut after
        m = MARGIN
        got = self._from_disk(dict(z=z, x=x, y=y, margin=m, min_px=READ_PX_M))
        if got is None:
            return None
        h, ok = got
        if not (ok[m:-m, m:-m] & (base != 0.0)).any():
            return None
        # Compute level_offset early so unlevelled / NotCached tiles skip 26 neighbour/layer reads and blurs.
        off = None
        if base_of is not None:
            off = self.level_offset(z, x, y, base_of, margin=m)
            if off is None:
                self._count("unlevelled")
                return None
        if base_near is not None:
            around = self._around(lambda zz, xx, yy: base if (xx, yy) == (x, y) else base_near(zz, xx, yy), z, x, y, m)
            base = around if around is not None else np.pad(base, m, mode="edge")
        else:
            base = np.pad(base, m, mode="edge")
        ok &= base != 0.0                           # the sea stays the sea
        if not ok[m:-m, m:-m].any():
            return None
        px_m = pixel_m(z, y)
        canopy = self._around(self.canopy, z, x, y, m)
        if canopy is None:
            canopy = np.zeros(h.shape, np.float32)
        else:
            canopy = gauss(canopy, CANOPY_SMOOTH_M / px_m)
        built = self._around(self._built_float, z, x, y, m)
        built = None if built is None else built > 0.5
        # the datum
        n = self.geoid.tile(z, x, y)
        if n is not None:
            n = np.pad(n, m, mode="edge")
            h = h - n
            self._count("geoid:egm2008")
        else:
            open_ = ok & (canopy < 1.0)
            if built is not None:
                open_ &= ~built
            d = (h - base)[open_] if open_.sum() >= MIN_OPEN_PX else (h - base)[ok]
            h = h - np.float32(np.median(d))
            self._count("geoid:offset")
        # the blunders (before anything is taken from the surface)
        far = ok & (np.abs(h - base) > MAX_DIFF_M)
        if far.any():
            ok &= ~far
            self._count("dropped_px", int(far.sum()))
        g = ground(h, canopy, built, ok, base, px_m, off) if ok.any() else None
        self._count("tiles")
        if g is not None:
            # the dense town: the mosaic's weight down where most of the ground round is built up (a street between
            # blocks is a few stereo pixels wide and reads at their roofs' height: the stereo model has no street
            # there); Mapterhorn's ground (its buildings already taken out, dsmground) there instead
            bd = gauss(built.astype(np.float32), DENSE_SIGMA_M / px_m) if built is not None else None
            g, ok, base = g[m:-m, m:-m], ok[m:-m, m:-m], base[m:-m, m:-m]
            wd = 1.0 if bd is None else np.clip((DENSE_HI - bd[m:-m, m:-m]) / (DENSE_HI - DENSE_LO), 0.0, 1.0)
            if off is not None:
                g = g - off[m:-m, m:-m]
            g = (base * (1.0 - wd) + g * wd).astype(np.float32)
        if g is None or not ok.any():
            self._count("empty")
            return None
        return np.where(ok, g, 0.0).astype(np.float32), ok

    # --- the level: the mosaic's ground moved to Mapterhorn's ---------------------------------------------------------
    def _cell_offset(self, cx, cy, base_of):
        """The mosaic's open ground less Mapterhorn's on LEVEL_Z cell (cx, cy) (the median over sparse_ground's points),
        or None where it has too few. Kept per process. NotCached propagates (the bytes are being fetched)."""
        key = (cx, cy)
        with self._lock:
            if key in self._offsets:
                return self._offsets[key]
        v = None
        got = self.sparse_ground(LEVEL_Z, cx, cy)
        if got is not None:
            lat, lon, h = got
            b = np.asarray(base_of(LEVEL_Z, cx, cy), np.float32)
            n = 2 ** LEVEL_Z
            fx = ((lon + 180.0) / 360.0 * n - cx) * b.shape[1] - 0.5
            fy = ((1 - dnp.arcsinh(dnp.tan(np.radians(lat))) / math.pi) / 2 * n - cy) * b.shape[0] - 0.5
            c = np.clip(np.round(fx).astype(np.int64), 0, b.shape[1] - 1)
            r = np.clip(np.round(fy).astype(np.int64), 0, b.shape[0] - 1)
            bv = b[r, c]
            keep = bv != 0.0                    # (not the sea)
            if keep.sum() >= 16:
                v = float(np.median(h[keep] - bv[keep]))
        with self._lock:
            self._offsets[key] = v
            while len(self._offsets) > 4096:
                self._offsets.pop(next(iter(self._offsets)))
        return v

    def level_offset(self, z, x, y, base_of, size=TILE, margin=0):
        """The offset (m) to take off the mosaic's ground on tile (z, x, y)'s pixels: the LEVEL_Z cells' offsets
        (_cell_offset), bilinear between their centres, a cell without one taking its neighbours' mean. A pure function
        of the position (every tile reads the same cells: no step at a tile's edge). None when none of the cells round
        has one (no open land in the dense town: the tile keeps Mapterhorn's heights)."""
        f = 2.0 ** (LEVEL_Z - z)
        i = (np.arange(-margin, size + margin) + 0.5) / size
        gx, gy = (x + i) * f - 0.5, (y + i) * f - 0.5        # in cell units, 0 at a cell's centre
        cx0, cy0 = int(math.floor(gx.min())), int(math.floor(gy.min()))
        cx1, cy1 = int(math.floor(gx.max())) + 1, int(math.floor(gy.max())) + 1
        grid = {}
        for cy in range(cy0 - 1, cy1 + 2):
            for cx in range(cx0 - 1, cx1 + 2):
                grid[(cx, cy)] = self._cell_offset(cx, cy, base_of)
        known = [v for v in grid.values() if v is not None]
        if not known:
            return None
        c = np.zeros((cy1 - cy0 + 1, cx1 - cx0 + 1))
        for j, cy in enumerate(range(cy0, cy1 + 1)):
            for k, cx in enumerate(range(cx0, cx1 + 1)):
                v = grid[(cx, cy)]
                if v is None:
                    near = [grid[(cx + a, cy + b)] for a in (-1, 0, 1) for b in (-1, 0, 1)
                            if grid.get((cx + a, cy + b)) is not None]
                    v = float(np.mean(near)) if near else float(np.mean(known))
                c[j, k] = v
        u, v = gx - cx0, gy - cy0
        iu = np.clip(np.floor(u).astype(np.int64), 0, max(0, c.shape[1] - 2))
        iv = np.clip(np.floor(v).astype(np.int64), 0, max(0, c.shape[0] - 2))
        if c.shape[1] == 1:
            c = np.hstack([c, c])
        if c.shape[0] == 1:
            c = np.vstack([c, c])
        fu, fv = np.clip(u - iu, 0, 1), np.clip(v - iv, 0, 1)
        top = c[iv][:, iu] * (1 - fu)[None, :] + c[iv][:, iu + 1] * fu[None, :]
        bot = c[iv + 1][:, iu] * (1 - fu)[None, :] + c[iv + 1][:, iu + 1] * fu[None, :]
        return (top * (1 - fv)[:, None] + bot * fv[:, None]).astype(np.float32)

    def _from_disk(self, args):
        """surface(**args): from the bytes on disk; where some are missing, they are fetched (WARM_WORKERS at a time)
        and the build waits for them up to WAIT_S, then reads them from the disk. Past that, NotCached: the tile keeps
        Mapterhorn's heights and the fetch goes on, so the next build of the place has them (PGC's bucket can be slow:
        the build never waits longer than WAIT_S on it)."""
        try:
            return self.surface(disk=True, **args)
        except NotCached:
            key = tuple(sorted(args.items()))
            with self._lock:
                fut = self._warming.get(key)
                if fut is None and len(self._warming) < WARM_QUEUE:
                    if self._warm_pool is None:
                        from concurrent.futures import ThreadPoolExecutor
                        self._warm_pool = ThreadPoolExecutor(WARM_WORKERS, thread_name_prefix="arcticdem-warm")
                    fut = self._warming[key] = self._warm_pool.submit(self._warm, key, args)
            if fut is not None and WAIT_S > 0:
                from concurrent.futures import TimeoutError as _Timeout
                try:
                    if fut.result(timeout=WAIT_S):
                        self._count("waited")
                        return self.surface(disk=True, **args)
                except _Timeout:
                    pass
                except NotCached:       # (fetched, but not all of it: the next build)
                    pass
            self._count("pending")
            raise

    def _warm(self, key, args):
        """Fetch what surface(**args) reads; True when it got it."""
        try:
            self.surface(**args)
            self._count("warmed")
            return True
        except Exception as e:          # (offline, the host down: asked again by the next build that needs it)
            log.debug("arcticdem warm %s: %s: %s", key, type(e).__name__, e)
            return False
        finally:
            with self._lock:
                self._warming.pop(key, None)

    def sparse_ground(self, z, x, y, size=BIAS_PX):
        """Ground points for lining a distant tile up with the near terrain (dem.py's bias, as for HRDEM): the
        mosaic's coarse overview (BIAS_M pixels) on a size x size grid, where ESA WorldCover says open land (not trees,
        buildings or water), brought to EGM2008. (lat, lon, h) arrays, or None where there are none. Network failures
        raise netfetch.FetchError."""
        got = self._from_disk(dict(z=z, x=x, y=y, size=size, min_px=BIAS_M))
        if got is None:
            return None
        h, ok = got
        n = self.geoid.tile(z, x, y, size)
        if n is None:
            return None             # (no EGM2008: no absolute level to line up with; the near tiles use offsets)
        import mapcells
        r = self.rasters().worldcover(mapcells.CellKey(z, x, y))
        lat, lon = tile_lat_lon(z, x, y, size)
        cls = r.sample(lon, lat)
        ok &= np.isin(cls, OPEN_CLASSES)
        if ok.sum() < 16:
            return None
        return np.asarray(lat[ok]), np.asarray(lon[ok]), (h - n)[ok].astype(np.float64)

    def _count(self, what, k=1):
        with self._lock:
            self.stats[what] = self.stats.get(what, 0) + k
