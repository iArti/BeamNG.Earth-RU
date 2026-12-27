"""Russian granite embankments and urban retaining walls (BeamNG.Earth-RU).

In Saint Petersburg, Moscow and other Russian cities, river and canal banks
(Neva, Strelka Vasilievskogo Ostrova, Moyka, Fontanka, Griboedov Canal,
Obvodny Canal, Moskva River, etc.) are mapped in OSM / Overture's
`infrastructure` layer as `barrier=retaining_wall`, `man_made=quay`,
`man_made=embankment`, and `wall=seawall`.

Upstream `fences.stone_walls` ignores `retaining_wall` / `quay` / `seawall`,
leaving coarse DEM slopes dipping into the water. Here, for Russia (`RU`) only,
we build solid granite vertical retaining walls + parapets (and a flush granite
promenade cap where the coarse DEM slopes down behind the bank) using the
existing `roadmesh._retaining_walls` colliding stone mesh pipeline.
"""
import json
import logging
import math
import os

import numpy as np

import countrybounds
import dnp
import fences
import mapcells
import mapgeom

log = logging.getLogger("earthd.ruembankments")

ON = os.environ.get("BNE_RU_EMBANKMENTS", "1").lower() not in {"0", "off", "false"}
VERSION = "ru-embank-v2"

WALL_CLASSES = frozenset({"retaining_wall", "seawall", "quay", "embankment"})
WATER_REACH_M = 18.0       # m: a retaining wall this close to a water polygon is a waterfront embankment
EMBANK_ROAD_REACH_M = 40.0 # m: river/canal shoreline this close to a "набережная" road gets a granite wall
MAPPED_WALL_DEDUP_M = 6.0  # m: skip shoreline auto-wall where a mapped retaining_wall already stands
STEP_M = 2.0               # m: polyline resampling step
MIN_LEN_M = 3.0            # m: ignore tiny stray fragments
BBOX_PAD_M = 12.0
PARAPET_H_M = 0.88         # m: classic SPb/Moscow granite embankment parapet height above sidewalk
PARAPET_THICK_M = 0.55     # m: granite parapet thickness
SHELF_THICK_M = 2.40       # m: flush granite promenade cap where coarse DEM slopes behind the bank
SHELF_DROP_M = 0.35        # m: minimum DEM drop behind the wall before adding the flush granite shelf
FOOT_DROP_M = 3.0          # m: minimum vertical drop below embankment level
FOOT_EXTRA_M = 2.5         # m: extra plunge below sampled water/low ground so no gap shows
DRY_MIN_STEP_M = 0.35      # m: minimum height step for a non-waterfront retaining wall without explicit height
DRY_PARAPET_M = 0.40       # m: default coping rise for dry retaining walls
SMOOTH_WIN = 5             # samples (~10 m) for gentle parapet top smoothing along embankment


def _in_russia(frame, box, country=None):
    if country is not None:
        return str(country).upper() == "RU"
    x0, y0, x1, y1 = box
    clat, clon, _ = frame.enu_to_geodetic((x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0)
    la, lo = float(clat), float(clon)
    if not (41.0 <= la <= 82.5 and (lo >= 19.5 or lo <= -168.5)):
        return False
    cc = countrybounds.bundled().at(la, lo)
    return cc == "RU"


def _parse_tags(feats, i):
    tags = feats.attrs.get("tags")
    if tags is None:
        return {}
    raw = tags[i]
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {str(k).strip().lower(): str(v).strip().lower() for k, v in raw.items()}
    try:
        values = json.loads(str(raw))
    except (TypeError, ValueError):
        return {}
    if not isinstance(values, dict):
        return {}
    return {str(k).strip().lower(): str(v).strip().lower() for k, v in values.items()}


def _is_embankment_feature(feats, i, tags):
    classes = feats.attrs.get("class")
    cls = str(classes[i]).strip().lower() if classes is not None else ""
    if cls in WALL_CLASSES:
        return True
    if tags.get("barrier") == "retaining_wall":
        return True
    if tags.get("man_made") in ("quay", "embankment"):
        return True
    if tags.get("wall") in ("seawall", "flood_wall", "retaining_wall"):
        return True
    return False


def _explicit_height(feats, i, tags):
    try:
        h = float(np.asarray(feats.attrs.get("height"))[i])
        if math.isfinite(h) and 0.15 <= h <= 6.0:
            return h
    except (TypeError, ValueError, IndexError):
        pass
    raw = tags.get("height", "")
    if raw:
        try:
            h = float(raw.replace("m", "").strip().replace(",", "."))
            if math.isfinite(h) and 0.15 <= h <= 6.0:
                return h
        except ValueError:
            pass
    return None


def _smooth_1d(vals, win=SMOOTH_WIN):
    n = len(vals)
    if n < 3 or win < 3:
        return vals
    w = min(win, n if n % 2 == 1 else n - 1)
    if w < 3:
        return vals
    pad = w // 2
    padded = np.pad(vals, (pad, pad), mode="edge")
    kernel = np.ones(w, np.float64) / w
    return np.convolve(padded, kernel, mode="valid")


def _water_boxes(frame, water_fn, keys, box):
    """Collect ENU bounding boxes and sampled edge points of nearby water features."""
    if water_fn is None:
        return []
    x0, y0, x1, y1 = box
    pad = WATER_REACH_M + BBOX_PAD_M
    segs = []
    seen = set()
    for key in keys:
        try:
            wf = water_fn(key)
        except Exception:
            continue
        if wf is None or not len(wf):
            continue
        boxes = wf.boxes(frame)
        for i in range(len(wf)):
            fid = str(wf.ids[i]) if getattr(wf, "ids", None) is not None else f"{key}:{i}"
            if fid in seen:
                continue
            b = boxes[i]
            if b[2] < x0 - pad or b[0] > x1 + pad or b[3] < y0 - pad or b[1] > y1 + pad:
                continue
            seen.add(fid)
            for part in wf.parts(i):
                if not part:
                    continue
                for ring in part:
                    if len(ring) < 2:
                        continue
                    e, n = mapgeom.enu_xy(wf, frame, np.asarray(ring, np.float64))
                    pts = np.column_stack((e, n))
                    p0, p1 = pts.min(0), pts.max(0)
                    if p1[0] < x0 - pad or p0[0] > x1 + pad or p1[1] < y0 - pad or p0[1] > y1 + pad:
                        continue
                    segs.append((p0, p1, pts))
    return segs


def _is_near_water(xy, water_segs):
    if not water_segs:
        return False
    lo, hi = xy.min(0), xy.max(0)
    probe = xy[::max(1, len(xy) // 8)]
    r2 = WATER_REACH_M * WATER_REACH_M
    for p0, p1, pts in water_segs:
        if (p1 < lo - WATER_REACH_M).any() or (p0 > hi + WATER_REACH_M).any():
            continue
        # Point-to-segment distance check against water ring edges.
        a, d = pts[:-1], np.diff(pts, axis=0)
        dd = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((probe[:, None, :] - a[None]) * d[None]).sum(2) / dd[None], 0.0, 1.0)
        foot = a[None] + t[..., None] * d[None]
        diff = foot - probe[:, None, :]
        if float((diff * diff).sum(2).min()) <= r2:
            return True
    return False


def _embankment_roads(frame, roads_fn, keys, box):
    """ENU polylines of roads named '*набережная*' / '*наб.*' near box."""
    if roads_fn is None:
        return []
    x0, y0, x1, y1 = box
    pad = EMBANK_ROAD_REACH_M + BBOX_PAD_M
    out = []
    seen = set()
    for key in keys:
        try:
            rf = roads_fn(key)
        except Exception:
            continue
        if rf is None or not len(rf):
            continue
        names = rf.attrs.get("name")
        if names is None:
            continue
        boxes = rf.boxes(frame)
        for i in range(len(rf)):
            if int(rf.kind[i]) != mapgeom.LINE:
                continue
            nm = str(names[i] or "").lower()
            if "набереж" not in nm and "наб." not in nm:
                continue
            b = boxes[i]
            if b[2] < x0 - pad or b[0] > x1 + pad or b[3] < y0 - pad or b[1] > y1 + pad:
                continue
            fid = str(rf.ids[i]) if getattr(rf, "ids", None) is not None else f"{key}:{i}"
            if fid in seen:
                continue
            seen.add(fid)
            for part in rf.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(rf, frame, np.asarray(part[0], np.float64))
                pts = np.column_stack((e, n))
                out.append((pts.min(0), pts.max(0), pts))
    return out


def _points_within(xy, seg_list, reach_m):
    """Bool mask (len(xy),) of points within reach_m of any polyline in seg_list."""
    hit = np.zeros(len(xy), bool)
    if not seg_list or not len(xy):
        return hit
    lo, hi = xy.min(0), xy.max(0)
    r2 = reach_m * reach_m
    for p0, p1, pts in seg_list:
        if (p1 < lo - reach_m).any() or (p0 > hi + reach_m).any():
            continue
        a, d = pts[:-1], np.diff(pts, axis=0)
        dd = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((xy[:, None, :] - a[None]) * d[None]).sum(2) / dd[None], 0.0, 1.0)
        foot = a[None] + t[..., None] * d[None]
        diff = foot - xy[:, None, :]
        hit |= (diff * diff).sum(2).min(1) <= r2
    return hit


def walls(frame, infra_fn, box, elev, roads=(), water_fn=None, roads_fn=None, country=None):
    """Granite embankment and retaining wall dicts for roadmesh._retaining_walls (RU only)."""
    if not ON or infra_fn is None or not _in_russia(frame, box, country=country):
        return []
    x0, y0, x1, y1 = map(float, box)
    la, lo, _ = frame.enu_to_geodetic(np.array([x0, x0, x1, x1]), np.array([y0, y1, y0, y1]), np.zeros(4))
    try:
        keys = mapcells.cells_for_points(la, lo, pad_lat=0.00015, pad_lon=0.00015, max_cells=64)
    except (ValueError, OverflowError):
        return []

    water_segs = _water_boxes(frame, water_fn, keys, (x0, y0, x1, y1))
    runs, seen = [], set()

    for key in keys:
        try:
            feats = infra_fn(key)
        except Exception as ex:
            log.debug("ruembankments: infrastructure cell %s unavailable: %s", key, ex)
            continue
        if feats is None or not len(feats):
            continue
        if feats.attrs.get("class") is None and feats.attrs.get("tags") is None:
            continue
        boxes = feats.boxes(frame)
        for i in range(len(feats)):
            fid = str(feats.ids[i])
            if fid in seen or int(feats.kind[i]) not in (mapgeom.LINE, mapgeom.POLYGON):
                continue
            b = boxes[i]
            if b[2] < x0 - BBOX_PAD_M or b[0] > x1 + BBOX_PAD_M or b[3] < y0 - BBOX_PAD_M or b[1] > y1 + BBOX_PAD_M:
                continue
            tags = _parse_tags(feats, i)
            if not _is_embankment_feature(feats, i, tags):
                continue
            seen.add(fid)
            if fences._deck_level_hint(feats, i):
                continue
            try:
                lv = float(np.asarray(feats.attrs.get("level"))[i])
            except (TypeError, ValueError, IndexError):
                lv = 0.0
            if lv != 0.0 and math.isfinite(lv):
                continue
            tag_h = _explicit_height(feats, i, tags)
            for part in feats.parts(i):
                if not part or len(part[0]) < 2:
                    continue
                e, n = mapgeom.enu_xy(feats, frame, np.asarray(part[0], np.float64))
                line = np.column_stack((e, n))
                total_len = float(dnp.hypot(*np.diff(line, axis=0).T).sum())
                if total_len < MIN_LEN_M:
                    continue
                bands = getattr(elev, "content_bands", None)
                if bands and bands.intersects(line, STEP_M):
                    continue
                xy = fences._resample(line, STEP_M)
                if len(xy) < 2:
                    continue
                mid = (xy[:-1] + xy[1:]) * 0.5
                keep = (mid[:, 0] >= x0) & (mid[:, 0] < x1) & (mid[:, 1] >= y0) & (mid[:, 1] < y1)
                if not keep.any():
                    continue
                if roads:
                    blocked = fences._near_road(xy, roads)
                    keep &= ~(blocked[:-1] | blocked[1:])
                near_water = _is_near_water(xy, water_segs)
                j = 0
                while j < len(keep):
                    if not keep[j]:
                        j += 1
                        continue
                    k = j
                    while k < len(keep) and keep[k]:
                        k += 1
                    seg = xy[j:k + 1]
                    if len(seg) >= 2 and float(dnp.hypot(*np.diff(seg, axis=0).T).sum()) >= 1.5:
                        runs.append((seg, tag_h, near_water))
                    j = k

    # Where OSM has no explicit retaining_wall along a named embankment road ("набережная"),
    # build granite walls along the river/canal water polygon shoreline beside that road.
    if water_segs and roads_fn is not None:
        emb_roads = _embankment_roads(frame, roads_fn, keys, (x0, y0, x1, y1))
        if emb_roads:
            mapped_segs = [(r[0].min(0), r[0].max(0), r[0]) for r in runs]
            for p0, p1, wpts in water_segs:
                if p1[0] < x0 - BBOX_PAD_M or p0[0] > x1 + BBOX_PAD_M \
                        or p1[1] < y0 - BBOX_PAD_M or p0[1] > y1 + BBOX_PAD_M:
                    continue
                xy = fences._resample(wpts, STEP_M)
                if len(xy) < 2:
                    continue
                mid = (xy[:-1] + xy[1:]) * 0.5
                keep = (mid[:, 0] >= x0) & (mid[:, 0] < x1) & (mid[:, 1] >= y0) & (mid[:, 1] < y1)
                if not keep.any():
                    continue
                near_emb = _points_within(mid, emb_roads, EMBANK_ROAD_REACH_M)
                keep &= near_emb
                if not keep.any():
                    continue
                if mapped_segs:
                    keep &= ~_points_within(mid, mapped_segs, MAPPED_WALL_DEDUP_M)
                if roads and keep.any():
                    blocked = fences._near_road(xy, roads)
                    keep &= ~(blocked[:-1] | blocked[1:])
                j = 0
                while j < len(keep):
                    if not keep[j]:
                        j += 1
                        continue
                    k = j
                    while k < len(keep) and keep[k]:
                        k += 1
                    seg = xy[j:k + 1]
                    if len(seg) >= 2 and float(dnp.hypot(*np.diff(seg, axis=0).T).sum()) >= MIN_LEN_M:
                        runs.append((seg, None, True))
                    j = k

    if not runs:
        return []

    # Vectorized elevation sampling at 5 lateral offsets for all runs in one call.
    normals = []
    sample_pts = []
    counts = []
    for xy, _tag_h, _nw in runs:
        d = np.gradient(xy, axis=0)
        d /= np.maximum(dnp.hypot(*d.T), 1e-9)[:, None]
        nl = np.column_stack((-d[:, 1], d[:, 0]))
        normals.append(nl)
        counts.append(len(xy))
        sample_pts.extend([xy, xy + nl * 2.5, xy + nl * 5.5, xy - nl * 2.5, xy - nl * 5.5])

    all_pts = np.concatenate(sample_pts, axis=0)
    lat, lon, _ = frame.enu_to_geodetic(all_pts[:, 0], all_pts[:, 1], np.zeros(len(all_pts)))
    _, _, all_z = frame.geodetic_to_enu(lat, lon, np.asarray(elev(lat, lon), np.float64))
    all_z = np.asarray(all_z, np.float64)

    out = []
    cursor = 0
    for (xy, tag_h, near_water), nl, n in zip(runs, normals, counts):
        z_mid = all_z[cursor:cursor + n]
        z_l1 = all_z[cursor + n:cursor + 2 * n]
        z_l2 = all_z[cursor + 2 * n:cursor + 3 * n]
        z_r1 = all_z[cursor + 3 * n:cursor + 4 * n]
        z_r2 = all_z[cursor + 4 * n:cursor + 5 * n]
        cursor += 5 * n

        left_hi = np.maximum(z_l1, z_l2)
        right_hi = np.maximum(z_r1, z_r2)
        if float(np.mean(left_hi)) >= float(np.mean(right_hi)):
            # Left (+nl) is land/embankment, right (-nl) is water/drop.
            tw = -nl
            z_land_raw = np.maximum(z_mid, left_hi)
            z_low = np.minimum(z_mid, np.minimum(z_r1, z_r2))
        else:
            # Right (-nl) is land/embankment, left (+nl) is water/drop.
            tw = nl
            z_land_raw = np.maximum(z_mid, right_hi)
            z_low = np.minimum(z_mid, np.minimum(z_l1, z_l2))

        step_h = float(np.mean(z_land_raw - z_low))
        if not near_water and tag_h is None and step_h < DRY_MIN_STEP_M:
            continue

        z_land = _smooth_1d(z_land_raw)

        if near_water:
            parapet_h = tag_h if (tag_h is not None and tag_h <= 1.5) else PARAPET_H_M
            top = z_land + parapet_h
            foot = np.minimum(z_low, z_land - FOOT_DROP_M) - FOOT_EXTRA_M
            out.append({
                "base": xy,
                "toward": tw,
                "top": top,
                "back_top": top.copy(),
                "foot": foot,
                "thick": np.full(n, PARAPET_THICK_M),
                "parapet": True,
                "all_stone": True,
                "concrete": False,
                "mountain": False,
                "rock": False,
            })
            # Where the coarse DEM already sloped down behind the wall, add a flush
            # granite promenade cap behind the parapet so the sidewalk stays level.
            if float(np.percentile(z_land - z_mid, 75)) >= SHELF_DROP_M:
                shelf_base = xy - tw * PARAPET_THICK_M
                out.append({
                    "base": shelf_base,
                    "toward": tw,
                    "top": z_land,
                    "back_top": z_land.copy(),
                    "foot": foot,
                    "thick": np.full(n, SHELF_THICK_M),
                    "parapet": True,
                    "all_stone": True,
                    "concrete": False,
                    "mountain": False,
                    "rock": False,
                })
        else:
            rise = tag_h if (tag_h is not None and tag_h <= 2.5) else DRY_PARAPET_M
            top = z_land + rise
            foot = np.minimum(z_low, z_land - 1.0) - 0.8
            out.append({
                "base": xy,
                "toward": tw,
                "top": top,
                "back_top": top.copy(),
                "foot": foot,
                "thick": np.full(n, PARAPET_THICK_M),
                "parapet": True,
                "all_stone": True,
                "concrete": False,
                "mountain": False,
                "rock": False,
            })

    return out
