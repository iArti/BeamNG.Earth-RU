"""FABDEM: Copernicus GLO-30 with its buildings and forests taken out, as the ground where Mapterhorn has no lidar
(BeamNG.Earth-RU).

Where Mapterhorn has no national lidar it is Copernicus GLO-30, a 30 m surface model; dsmground takes the buildings
out of it, but in a town built up wall to wall their trace stays (mounds and plateaus on streets that are flat).
FABDEM (Hawker et al. 2022, University of Bristol and Fathom) is the same model with its building and tree height
biases removed by machine learning: the ground at the same 1 arc-second grid, on the same datum (EGM2008).

Data: FABDEM V1-2, 1 x 1 degree Cloud-Optimised GeoTIFFs (float32 metres, DEFLATE, ~16 MB each), named by their
south-west corner, in 10 x 10 degree folders; the mirror on Hugging Face (TILE_URL; the University of Bristol's
repository, doi:10.5523/bris.s5hqmjcdj8yo2ibzi9b4ew3sn, is the original). A tile is downloaded whole once (the mirror
answers through a redirect to its CDN) into <cache>/dem/fabdem/<RELEASE>/ and read from there.

Licence: CC BY-NC-SA 4.0 (non-commercial; derivatives under the same licence), with Copernicus' required statement
(ATTRIBUTION).

    f = Fabdem(dem_cache_dir)
    got = f.tile(z, x, y)      # heights float32 [512, 512] on dem.py's grid, or None (no file there)
"""
import logging
import math
import os
import threading
import urllib.request
from collections import OrderedDict

import numpy as np

import cog as cogmod
import dnp
import netfetch
import rangeread

log = logging.getLogger("earthd.fabdem")

SOURCE = "fabdem"
RELEASE = "v1-2"
TILE_URL = ("https://huggingface.co/datasets/pavelzaitsau/fabdem-v12/resolve/main/tiles/"
            "{folder}_FABDEM_V1-2/{name}_FABDEM_V1-2.tif")
ATTRIBUTION = ("FABDEM V1-2 (Hawker et al. 2022, University of Bristol / Fathom), CC BY-NC-SA 4.0; produced using "
               "Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018 "
               "provided under COPERNICUS by the European Union and ESA; all rights reserved")
TILE = 512
NODATA_LIMIT = -1000.0
MAX_LAT, MIN_LAT = 80.0, -60.0      # the data's extent
DOWNLOAD_TIMEOUT_S = 300.0
TILE_CACHE_BYTES = 16 * 1024 * 1024    # (per process: ~20 server processes, memory-bound; a z12 tile reads ~2 MB)
COGS_KEPT = 4


class NotCached(netfetch.Deferred):
    """The FABDEM file a tile needs is not on disk yet (it is being downloaded)."""


def name_of(lat_sw, lon_sw):
    return f"{'N' if lat_sw >= 0 else 'S'}{abs(lat_sw):02d}{'E' if lon_sw >= 0 else 'W'}{abs(lon_sw):03d}"


def folder_of(lat_sw, lon_sw):
    a, o = (lat_sw // 10) * 10, (lon_sw // 10) * 10
    return f"{name_of(a, o)}-{name_of(a + 10, o + 10)}"


def tile_url(lat_sw, lon_sw):
    return TILE_URL.format(folder=folder_of(lat_sw, lon_sw), name=name_of(lat_sw, lon_sw))


class _LocalFile:
    """Direct byte-range reader over a downloaded local GeoTIFF (no block-cache duplication on disk)."""

    def __init__(self, path):
        self.path = path
        self.size = os.path.getsize(path)
        self._lock = threading.Lock()
        self._fp = open(path, "rb")

    def read(self, start, end, kind="demand"):
        a = max(0, int(start))
        b = min(self.size, int(end))
        if b <= a:
            return b""
        with self._lock:
            if self._fp is None:
                self._fp = open(self.path, "rb")
            self._fp.seek(a)
            return self._fp.read(b - a)

    def close(self):
        with self._lock:
            if self._fp is not None:
                try:
                    self._fp.close()
                except OSError:
                    pass
                self._fp = None

    def __del__(self):
        self.close()


class Fabdem:
    def __init__(self, dem_cache_dir):
        self.dir = os.path.join(dem_cache_dir, SOURCE, RELEASE)
        self._cogs = OrderedDict()
        self._tiles = cogmod.TileCache(TILE_CACHE_BYTES)
        self._lock = threading.Lock()
        self._downloading = {}
        self._missing = set()           # files the mirror does not have (the sea, past the extent)

    # --- files ------------------------------------------------------------------------------------------------------
    def path_of(self, lat_sw, lon_sw):
        return os.path.join(self.dir, name_of(lat_sw, lon_sw) + ".tif")

    def download(self, lat_sw, lon_sw):
        """Download one tile (whole, atomically). True when it is on disk; False when the mirror has none."""
        path = self.path_of(lat_sw, lon_sw)
        if os.path.exists(path):
            return True
        os.makedirs(self.dir, exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.part"
        req = urllib.request.Request(tile_url(lat_sw, lon_sw), headers={"User-Agent": "BeamNG.Earth"})
        try:
            with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_S) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(tmp, path)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                with self._lock:
                    self._missing.add((lat_sw, lon_sw))
                return False
            raise
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    def ensure(self, lat_sw, lon_sw, wait_s):
        """Is the tile on disk (downloading it, waiting up to wait_s)? Raises NotCached past the wait (the download
        goes on); False where the mirror has no such tile."""
        if os.path.exists(self.path_of(lat_sw, lon_sw)):
            return True
        key = (lat_sw, lon_sw)
        with self._lock:
            if key in self._missing:
                return False
            th = self._downloading.get(key)
            if th is None:
                def run():
                    try:
                        self.download(*key)
                    except Exception as e:      # (offline, the mirror down: asked again by a later build)
                        log.info("FABDEM %s: %s: %s", name_of(*key), type(e).__name__, e)
                    finally:
                        with self._lock:
                            self._downloading.pop(key, None)
                th = self._downloading[key] = threading.Thread(target=run, name="fabdem-dl", daemon=True)
                th.start()
        th.join(max(0.0, wait_s))
        if os.path.exists(self.path_of(lat_sw, lon_sw)):
            return True
        with self._lock:
            if key in self._missing:
                return False
        raise NotCached(f"FABDEM {name_of(*key)}: downloading")

    def clear_memory(self):
        """Drop the decoded blocks and the open files (Dem.clear_memory: budget's shed under memory pressure)."""
        with self._tiles._lock:
            self._tiles._d.clear()
            self._tiles.bytes = 0
        with self._lock:
            cogs = list(self._cogs.values())
            self._cogs.clear()
        for c in cogs:
            if hasattr(c.remote, "close"):
                c.remote.close()

    def _cog(self, lat_sw, lon_sw):
        key = (lat_sw, lon_sw)
        with self._lock:
            if key in self._cogs:
                self._cogs.move_to_end(key)
                return self._cogs[key]
        path = self.path_of(lat_sw, lon_sw)
        c = cogmod.Cog(_LocalFile(path), "demand", tiles=self._tiles)
        evicted = []
        with self._lock:
            self._cogs[key] = c
            while len(self._cogs) > COGS_KEPT:
                _, old = self._cogs.popitem(last=False)
                evicted.append(old)
        for old in evicted:
            if hasattr(old.remote, "close"):
                old.remote.close()
        return c

    # --- sampling ---------------------------------------------------------------------------------------------------
    def tile(self, z, x, y, wait_s=15.0, size=TILE):
        """Heights on Web-Mercator tile (z, x, y)'s pixel centres (bilinear), or None where no file covers it. NotCached
        while a file it needs is downloading (past wait_s)."""
        n = 2 ** z
        i = (np.arange(size) + 0.5) / size
        lon = (x + i) / n * 360.0 - 180.0
        lat = np.degrees(dnp.arctan(dnp.sinh(np.pi * (1 - 2 * (y + i) / n))))
        if lat.max() > MAX_LAT or lat.min() < MIN_LAT:
            return None
        out = np.full((size, size), np.nan, np.float32)
        fa = np.floor(lat).astype(np.int64)
        fo = np.floor(lon).astype(np.int64)
        a0, a1 = int(fa.min()), int(fa.max())
        o0, o1 = int(fo.min()), int(fo.max())
        for a in range(a0, a1 + 1):
            ri = np.flatnonzero(fa == a)
            if not len(ri):
                continue
            r_start, r_end = int(ri[0]), int(ri[-1]) + 1
            lat_sub = lat[r_start:r_end]
            for o in range(o0, o1 + 1):
                ci = np.flatnonzero(fo == o)
                if not len(ci):
                    continue
                if not self.ensure(a, o, wait_s):
                    continue
                c_start, c_end = int(ci[0]), int(ci[-1]) + 1
                lon_sub = lon[c_start:c_end]
                c = self._cog(a, o)
                col, _ = c.pixel_of(lon_sub, np.full(len(lon_sub), float(lat_sub[0])))
                _, row = c.pixel_of(np.full(len(lat_sub), float(lon_sub[0])), lat_sub)
                col, row = col - 0.5, row - 0.5
                c0, r0 = int(math.floor(float(col.min()))) - 1, int(math.floor(float(row.min()))) - 1
                c1, r1 = int(math.floor(float(col.max()))) + 3, int(math.floor(float(row.max()))) + 3
                win = c.read_window(c0, r0, c1 - c0, r1 - r0).astype(np.float32)
                bad = ~np.isfinite(win) | (win < NODATA_LIMIT)
                if c.nodata is not None:
                    bad |= win == np.float32(c.nodata)
                win = np.where(bad, np.nan, win)
                u, v = col - c0, row - r0
                u0 = np.clip(np.floor(u).astype(np.int64), 0, win.shape[1] - 2)
                v0 = np.clip(np.floor(v).astype(np.int64), 0, win.shape[0] - 2)
                fu = (u - u0).astype(np.float32)[None, :]
                fv = (v - v0).astype(np.float32)[:, None]
                w0, w1 = win[v0], win[v0 + 1]
                h = ((w0[:, u0] * (1.0 - fu) + w0[:, u0 + 1] * fu) * (1.0 - fv)
                     + (w1[:, u0] * (1.0 - fu) + w1[:, u0 + 1] * fu) * fv)
                out[r_start:r_end, c_start:c_end] = h
        if np.isnan(out).all():
            return None
        return out
