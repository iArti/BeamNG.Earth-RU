"""Streets whose sidewalks are mapped as their own lines get no guessed ones (BeamNG.Earth-RU).

Russia's mappers (and many elsewhere) draw a street's sidewalks as footway=sidewalk lines beside it and leave the street
itself without a sidewalk tag: in Saint Petersburg and its surroundings most map cells have dozens to over a hundred
such lines and almost no tagged street. The road rules then guessed a sidewalk on both sides of every
town street (roads.has_sidewalks' class and land-cover rule) and the mapped line was drawn beside it as well: two
sidewalks, the mapped one where it really is, the guessed one at the curb.

apply(feats) reads a roads layer's own sidewalk lines (europewalks.mapped_walk's test: class footway with subclass,
footway tag or rule "sidewalk") and, for each street (SIDEWALK_CLASSES and trunks) without a sidewalk tag, measures
along it (every STEP_M) which share of its length has such a line SIDE_MIN_M..SIDE_MAX_M off its centreline, running
within MAX_ANGLE_DEG of it. A street with COVER_MIN of its length seen on either side is tagged "separate" (the map's
own word for it: no guessed sidewalk, roads.SIDEWALK_TAG), so its mapped lines are its sidewalks. Done once per layer
(kept on it), before the road specs read the tags.
"""
import math

import numpy as np

import dmath
import dnp

VERSION = "ru-sidewalks-v3"         # the road specs' & Russian road-tile cache key carries it
STREETS = {"residential", "tertiary", "secondary", "primary", "unclassified", "living_street", "trunk"}
WALK_CLASSES = frozenset({"footway", "path", "cycleway"})
WALK_DEFAULT_W = {"footway": 1.5, "path": 1.5, "cycleway": 1.8}
SIDEWALK_DEFAULT_W = 2.5            # default width (m) for footway=sidewalk along streets when OSM has no width tag
WALK_HEIGHT_M = 0.035               # raised 3.5 cm (same as europewalks.mapped_walk)
WALK_SETBACK_M = 0.2
STEP_M = 10.0
SIDE_MIN_M = 1.5                    # a sidewalk line's distance from the street's centreline: at least ...
SIDE_MAX_M = 28.0                   # ... and at most (a wide avenue's sidewalk behind its lawns)
MAX_ANGLE_DEG = 30.0
ALONG_MAX_M = 3.0                   # the nearest point of a line this far at most ahead of or behind the sample
COVER_MIN = 0.3                     # the share of a street's length with a sidewalk line beside it, either side


def _is_sidewalk(feats, cls, sub, footway, rule_value, sub_rules, i):
    if cls[i] != "footway" or int(feats.kind[i]) != 2:
        return False
    return ((sub is not None and str(sub[i]) == "sidewalk") or (footway is not None and str(footway[i]) == "sidewalk")
            or rule_value(sub_rules, i) == "sidewalk")


def _lines(feats, i):
    out = []
    for p in range(feats.part_off[i], feats.part_off[i + 1]):
        for r in range(feats.ring_off[p], feats.ring_off[p + 1]):
            a, b = feats.coord_off[r], feats.coord_off[r + 1]
            if b - a >= 2:
                out.append(np.asarray(feats.lonlat[a:b], np.float64))
    return out


def coverage(street, segs, step=STEP_M):
    """(left share, right share) of a street polyline (k, 2 metres) with a sidewalk segment (m, 4: x0 y0 x1 y1) beside
    it at each STEP_M sample: SIDE_MIN_M..SIDE_MAX_M off, within MAX_ANGLE_DEG. Pure."""
    if len(street) < 2 or not len(segs):
        return 0.0, 0.0
    d = np.diff(street, axis=0)
    seg_len = dnp.hypot(d[:, 0], d[:, 1])
    total = float(seg_len.sum())
    if total < 1.0:
        return 0.0, 0.0
    at = np.arange(step / 2, total, step)
    if not len(at):                     # (a piece shorter than half a step: its middle)
        at = np.array([total / 2])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    k = np.clip(np.searchsorted(cum, at, side="right") - 1, 0, len(d) - 1)
    t = (at - cum[k]) / np.maximum(seg_len[k], 1e-9)
    pts = street[k] + d[k] * t[:, None]
    dirs = d[k] / np.maximum(seg_len[k], 1e-9)[:, None]
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a
    ab_len2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    ab_len = np.sqrt(ab_len2)
    ab_dir = ab / np.maximum(ab_len, 1e-9)[:, None]
    ab_len2_safe = np.maximum(ab_len2, 1e-9)
    cos_min = dmath.cos(math.radians(MAX_ANGLE_DEG))
    min_d2, max_d2 = SIDE_MIN_M * SIDE_MIN_M, SIDE_MAX_M * SIDE_MAX_M
    n = len(pts)
    has_left = np.zeros(n, bool)
    has_right = np.zeros(n, bool)
    # Process in chunks of sample points so memory stays bounded even for very long streets.
    chunk = max(1, 32768 // max(1, len(segs)))
    for p0 in range(0, n, chunk):
        p1 = min(n, p0 + chunk)
        pts_c = pts[p0:p1]
        dirs_c = dirs[p0:p1]
        par = np.abs(dirs_c @ ab_dir.T) >= cos_min
        if not par.any():
            continue
        pi, si = np.nonzero(par)
        ap = pts_c[pi] - a[si]
        s = np.clip((ap[:, 0] * ab[si, 0] + ap[:, 1] * ab[si, 1]) / ab_len2_safe[si], 0.0, 1.0)
        vx = a[si, 0] + ab[si, 0] * s - pts_c[pi, 0]
        vy = a[si, 1] + ab[si, 1] * s - pts_c[pi, 1]
        dist2 = vx * vx + vy * vy
        abreast = np.abs(vx * dirs_c[pi, 0] + vy * dirs_c[pi, 1]) <= ALONG_MAX_M
        ok = abreast & (dist2 >= min_d2) & (dist2 <= max_d2)
        if not ok.any():
            continue
        pi_ok = pi[ok]
        cross = dirs_c[pi_ok, 0] * vy[ok] - dirs_c[pi_ok, 1] * vx[ok]
        has_left[p0 + pi_ok[cross > 0]] = True
        has_right[p0 + pi_ok[cross < 0]] = True
    return int(has_left.sum()) / n, int(has_right.sum()) / n


def apply(feats):
    """Tag the layer's streets with sidewalks mapped beside them "separate" (osm_sidewalk), once per layer. Never fails:
    whatever goes wrong here leaves the tags as they were (the road specs must be made)."""
    st = feats.__dict__
    if st.get("_ru_sidewalks") is not None or not len(feats):
        return
    st["_ru_sidewalks"] = 0
    try:
        _apply(feats)
    except Exception as e:      # (a layer this does not understand: the class rule, as upstream)
        import logging
        logging.getLogger("earthd.rusidewalks").warning("sidewalks from the map's lines: %s: %s", type(e).__name__, e)


def _apply(feats):
    st = feats.__dict__
    a = feats.attrs
    cls_col = a.get("class")
    if cls_col is None:
        return
    cls = cls_col.astype(str)
    sub, footway = a.get("subclass"), a.get("osm_footway")
    import roads
    rule_value = roads._rule_value
    sub_rules = feats.rules.get("subclass")
    walk_ids = [i for i in np.flatnonzero(cls == "footway").tolist()
                if _is_sidewalk(feats, cls, sub, footway, rule_value, sub_rules, i)]
    if not walk_ids:
        return
    lat0 = float(np.mean(feats.lonlat[:, 1]))
    lon0 = float(np.mean(feats.lonlat[:, 0]))
    import europewalks
    if europewalks.enabled() and europewalks.country_for(lon0, lat0) is not None:
        return              # (upstream's European street edges replace a guessed walk by a mapped one side by side)
    try:
        import countrybounds
        cc = countrybounds.bundled().at(lat0, lon0)
        if cc is not None and cc != "RU":
            return          # (keep upstream's sidewalk rules outside Russia)
    except Exception:
        pass
    kx, ky = 111320.0 * dmath.cos(math.radians(lat0)), 110574.0

    def xy(ll):
        return np.column_stack([ll[:, 0] * kx, ll[:, 1] * ky])
    segs = []
    for i in walk_ids:
        for line in _lines(feats, i):
            q = xy(line)
            segs.append(np.column_stack([q[:-1], q[1:]]))
    segs = np.concatenate(segs) if segs else np.zeros((0, 4))
    lo = np.minimum(segs[:, :2], segs[:, 2:])
    hi = np.maximum(segs[:, :2], segs[:, 2:])
    # Spatial grid index over sidewalk segments to avoid O(streets x segments) scans in dense urban cells.
    grid_m = 64.0
    use_grid = len(segs) > 64
    grid = {}
    if use_grid:
        gx0 = np.floor(lo[:, 0] / grid_m).astype(np.int64).tolist()
        gy0 = np.floor(lo[:, 1] / grid_m).astype(np.int64).tolist()
        gx1 = np.floor(hi[:, 0] / grid_m).astype(np.int64).tolist()
        gy1 = np.floor(hi[:, 1] / grid_m).astype(np.int64).tolist()
        for idx in range(len(segs)):
            for gx in range(gx0[idx], gx1[idx] + 1):
                for gy in range(gy0[idx], gy1[idx] + 1):
                    grid.setdefault((gx, gy), []).append(idx)
    tags = a.get("osm_sidewalk")
    tags = np.array([""] * len(feats), dtype=object) if tags is None else np.array(tags, dtype=object)
    changed = 0
    for i in np.flatnonzero(np.isin(cls, list(STREETS))).tolist():
        if str(tags[i] or "").strip() not in ("", "None", "nan"):
            continue                        # (the street's own tag says)
        best = 0.0
        for line in _lines(feats, i):
            q = xy(line)
            bx0, by0 = q.min(0) - SIDE_MAX_M
            bx1, by1 = q.max(0) + SIDE_MAX_M
            if use_grid:
                cand = set()
                for gx in range(int(math.floor(bx0 / grid_m)), int(math.floor(bx1 / grid_m)) + 1):
                    for gy in range(int(math.floor(by0 / grid_m)), int(math.floor(by1 / grid_m)) + 1):
                        bucket = grid.get((gx, gy))
                        if bucket:
                            cand.update(bucket)
                if not cand:
                    continue
                ci = np.fromiter(cand, dtype=np.int64, count=len(cand))
                m = (hi[ci, 0] >= bx0) & (lo[ci, 0] <= bx1) & (hi[ci, 1] >= by0) & (lo[ci, 1] <= by1)
                if m.any():
                    best = max(best, *coverage(q, segs[ci[m]]))
            else:
                m = (hi[:, 0] >= bx0) & (lo[:, 0] <= bx1) & (hi[:, 1] >= by0) & (lo[:, 1] <= by1)
                if m.any():
                    best = max(best, *coverage(q, segs[m]))
            if best >= COVER_MIN:
                break
        if best >= COVER_MIN:
            tags[i] = "separate"
            changed += 1
    if changed:
        a["osm_sidewalk"] = tags
    st["_ru_sidewalks"] = changed


def _is_ru(lat, lon, country=None):
    """Whether (lat, lon) is in Russia (explicit country code first, else bundled country borders)."""
    if country is not None:
        return str(country).upper() == "RU"
    try:
        import countrybounds
        cc = countrybounds.bundled().at(float(lat), float(lon))
        return cc == "RU"
    except Exception:
        return False


def mapped_walk(feats, i):
    """Profile (europewalks.Walk) of a Russian sidewalk, park/courtyard path, or cycleway mapped as its own line."""
    import europewalks
    import mapgeom
    import roads

    classes = feats.attrs.get("class")
    if classes is None or int(feats.kind[i]) != mapgeom.LINE:
        return None
    cls = str(classes[i])
    if cls not in WALK_CLASSES:
        return None
    if roads.unbuilt(feats, i):
        return None
    # Skip crosswalks so raised 3D walk strips do not poke into junctions / carriageways.
    subclasses = feats.attrs.get("subclass")
    footways = feats.attrs.get("osm_footway")
    sub_rule = roads._rule_value(feats.rules.get("subclass"), i)
    if ((subclasses is not None and str(subclasses[i]) == "crossing")
            or (footways is not None and str(footways[i]) == "crossing")
            or sub_rule == "crossing"):
        return None
    is_sidewalk = (cls == "footway" and (
        (subclasses is not None and str(subclasses[i]) == "sidewalk")
        or (footways is not None and str(footways[i]) == "sidewalk")
        or sub_rule == "sidewalk"
    ))
    default_w = SIDEWALK_DEFAULT_W if is_sidewalk else WALK_DEFAULT_W[cls]
    width = roads._osm(feats, "width", i, 0.55, 12.0)
    if width is None:
        width = roads._rule_value(feats.rules.get("width"), i)
    width = float(width) if width is not None and 0.55 <= float(width) <= 12.0 else default_w
    raw = str(roads._surface_value(feats, i) or "").strip().lower()
    # Cycleways and sidewalks share the exact same surface palette (visually identical unless OSM tags differ).
    surface = europewalks.MAPPED_SURFACE.get(raw, europewalks.MAPPED_SURFACE.get(roads.surface_token(raw), "light_asphalt"))
    return europewalks.Walk(width, WALK_SETBACK_M, WALK_HEIGHT_M, surface)


def mapped_walks(frame, cells, near, country=None, skip_fids=()):
    """Ground sidewalks, park/courtyard footways/paths, and cycleways in Russia from Overture's road layer."""
    if not _is_ru(frame.lat0, frame.lon0, country):
        return []
    import mapgeom
    import roads

    skip = set(skip_fids) if skip_fids else set()
    result = {}
    x0, y0, x1, y1 = near
    for feats in cells:
        if feats is None or not len(feats):
            continue
        boxes = feats.boxes(frame)
        eligible = np.flatnonzero((boxes[:, 2] >= x0) & (boxes[:, 0] <= x1)
                                  & (boxes[:, 3] >= y0) & (boxes[:, 1] <= y1))
        for i in eligible.tolist():
            fid = str(feats.ids[i])
            if fid in result or fid in skip:
                continue
            walk = mapped_walk(feats, i)
            if walk is None:
                continue
            for ring in roads.ground_parts(feats, i):
                e, n = mapgeom.enu_xy(feats, frame, ring)
                points = np.c_[e, n, np.zeros(len(e))]
                for line in roads.clip_polyline(points, *near):
                    result.setdefault(fid, []).append((line, walk))
    return [(fid, line, walk) for fid, paths in result.items() for line, walk in paths]
