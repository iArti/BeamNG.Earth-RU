#!/usr/bin/env python3
"""Download ArcticDEM's ground data for an area ahead of a drive (BeamNG.Earth-RU).

The server reads the ArcticDEM mosaic from the disk only while it builds the terrain (arcticdem._from_disk: PGC's bucket
can be slow), so a first visit to a place shows Mapterhorn's coarser ground until the background fetch is done. This
fetches, for every z15 tile of the box, what the server will read there: the mosaic's 4 m overview with the tiles'
margins (arcticdem.READ_PX_M, MARGIN), the coarse overview the distant tiles are lined up with (BIAS_M, z12-z14), the
land cover, and the geoid's corners. Into the server's cache folder (the one in use: apppaths' app.json, else the
default), where the next start finds it.

    python tools/precache_arcticdem.py --bbox SOUTH WEST NORTH EAST [--cache DIR] [--workers 4]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import npyfirst  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
sys.path.insert(0, os.path.join(HERE, ".."))

import arcticdem  # noqa: E402
import netfetch  # noqa: E402


def cache_dir():
    import apppaths
    return apppaths.saved_cache_dir() or apppaths.default_cache_dir()


def tiles(south, west, north, east, z):
    """Web-Mercator tiles (x, y) of zoom z over the box."""
    import math
    n = 2 ** z

    def xy(lat, lon):
        x = int((lon + 180.0) / 360.0 * n)
        y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
        return x, y
    x0, y1 = xy(south, west)
    x1, y0 = xy(north, east)
    return [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("SOUTH", "WEST", "NORTH", "EAST"), required=True)
    ap.add_argument("--cache", help="the server's cache folder (default: the one the app uses)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    root = args.cache or cache_dir()
    print(f"cache: {root}")
    a = arcticdem.ArcticDem(os.path.join(root, "dem"), netfetch.Fetcher())
    s, w, n, e = args.bbox
    near = [(15, x, y) for x, y in tiles(s, w, n, e, 15) if arcticdem.covers(15, x, y)]
    far = [(z, x, y) for z in (12, 13, 14) for x, y in tiles(s, w, n, e, z) if arcticdem.covers(z, x, y)]
    print(f"{len(near)} near tiles (z15), {len(far)} distant ones (z12-z14)")

    def near_job(t):
        z, x, y = t
        got = a.surface(z, x, y, margin=arcticdem.MARGIN, min_px=arcticdem.READ_PX_M)
        a.built(z, x, y)
        a.canopy(z, x, y)
        if got is not None:
            a.geoid.tile(z, x, y)
        return got is not None

    def far_job(t):
        z, x, y = t
        return a.surface(z, x, y, size=arcticdem.BIAS_PX, min_px=arcticdem.BIAS_M) is not None

    t0, done, with_data, failed = time.time(), 0, 0, 0
    jobs = [(far_job, t) for t in far] + [(near_job, t) for t in near]
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(fn, t): t for fn, t in jobs}
        for f in as_completed(futs):
            done += 1
            try:
                with_data += bool(f.result())
            except Exception as ex:          # (counted; a later run fetches what is missing)
                failed += 1
                print(f"  {futs[f]}: {type(ex).__name__}: {ex}", flush=True)
            if done % 20 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"  {done}/{len(jobs)} tiles, {with_data} with ArcticDEM data, {failed} failed, {el:.0f} s",
                      flush=True)
    print("done" if not failed else f"done, {failed} failed: run again to fetch them")


if __name__ == "__main__":
    main()
