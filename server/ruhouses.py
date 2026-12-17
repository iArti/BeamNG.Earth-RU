"""Russian five-storey panel khrushchevka placement for known OSM series.

Matches the explicit pilot catalogue plus any rectangular five-storey flat-roof
residential building in Russia whose OSM `design:ref` (or `design:code:SPb`)
identifies a known Soviet panel khrushchevka series (1ЛГ-507, 1ЛГ-504, 1-335,
1-464, 1-515, 1-467, 1-468, 1-506, 1-300, 1МГ-300, К-7, II-32, Г-2И..5И, ОД).

Candidate OSM way/relation IDs are pre-filtered locally by country (RU), floor
count, roof shape, and rectangularity, then hydrated in small cached batches
from api.openstreetmap.org. Each section belongs to one road tile; replacement
footprints reach every intersected tile. Normal procedural buildings remain the
fallback when the asset or tags are unavailable. Lean wall colliders stay in use.
"""
import functools
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from concurrent.futures import CancelledError
from pathlib import Path

import numpy as np

import countrybounds
import dnp
import mapgeom
import netfetch

log = logging.getLogger("earthd.ruhouses")
ON = os.environ.get("BNE_RU_HOUSES", "1").lower() not in {"0", "off", "false"}
VERSION = 2
PREFIX = "ru_khrush_"
HERE = Path(__file__).resolve().parent
CATALOGUE = HERE / "data" / "ru_houses_pilot.json"

TAGS_CACHE_DIR = "ru-houses-tags-v1"
TAGS_TTL_S = 30 * 86400
TAGS_RETRY_S = 60.0
TAGS_BATCH = 64

_ALLOWED_CLASSES = {"", "yes", "building", "residential", "apartments"}
_PITCHED_ROOFS = {
    "gabled", "hipped", "pyramidal", "gambrel", "mansard",
    "dome", "onion", "half-hipped", "round", "saltbox", "skillion",
}
_NON_PANEL_MATERIALS = {"brick", "wood", "timber", "log", "stone", "glass", "metal"}

# Cyrillic -> Latin lookalike folding so OSM typos/mixed scripts match consistently.
_CYR_TO_LAT = str.maketrans({
    "А": "A", "Б": "B", "В": "B", "Г": "G", "Д": "D", "Е": "E", "Ё": "E",
    "И": "I", "Й": "I", "К": "K", "Л": "L", "М": "M", "Н": "H", "О": "O",
    "П": "P", "Р": "P", "С": "C", "Т": "T", "У": "Y", "Х": "X",
    "–": "-", "—": "-", "−": "-",
})

# Known 5-storey Soviet panel khrushchevka series (normalized uppercase ASCII).
_PANEL_SERIES_RE = re.compile(
    r"^(?:"
    r"1(?:LG)?-?507[A-Z0-9/-]*|"
    r"507[-/].*|"
    r"1(?:LG)?-?504[A-Z0-9/-]*|"
    r"504[-/].*|"
    r"1(?:LG)?-?502[A-Z0-9/-]*|"
    r"502[-/].*|"
    r"1(?:LG)?-?506[A-Z0-9/-]*|"
    r"1-?335[A-Z0-9/-]*|"
    r"335[-/].*|"
    r"1-?464[A-Z0-9/-]*|"
    r"1-?467[A-Z0-9/-]*|"
    r"1-?468[A-Z0-9/-]*|"
    r"1-?515(?![/-]9)[A-Z0-9/-]*|"
    r"1-?300[A-Z0-9/-]*|"
    r"1MG-?300[A-Z0-9/-]*|"
    r"K-?7(?:[-/].*)?|"
    r"II-?32(?:[-/].*)?|"
    r"G-[2-5]I(?:[-/].*)?|"
    r"OD(?:[-/].*)?"
    r")$"
)

_MEM_TAGS = {}
_MEM_LOCK = threading.Lock()
_FAILED_UNTIL = 0.0


@functools.lru_cache(maxsize=1)
def catalogue():
    try:
        data = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("Russian house pilot unavailable: %s", e)
        return {"buildings": [], "by_osm": {}, "bounds": None}
    rings = [r["ring"] for r in data["buildings"]]
    points = np.concatenate(rings)
    data["bounds"] = (float(points[:, 1].min()), float(points[:, 0].min()),
                      float(points[:, 1].max()), float(points[:, 0].max()))
    data["by_osm"] = {r["osm"]: r for r in data["buildings"]}
    return data


def asset_path():
    """The one source asset, or its bundled copy in a packaged app."""
    name = catalogue()["model"]
    source = HERE.parent / "local_models" / name
    return source if source.is_file() else HERE / "data" / "ru_houses" / name


@functools.lru_cache(maxsize=4)
def _asset_signature(path, size, mtime):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature():
    if not ON:
        return None
    try:
        p = asset_path()
        st = p.stat()
        return (VERSION, hashlib.sha256(CATALOGUE.read_bytes()).hexdigest()[:16],
                _asset_signature(str(p), st.st_size, st.st_mtime_ns))
    except (OSError, ValueError, KeyError):
        return None


def _in_russia(frame, box, country=None):
    if country is not None:
        return str(country).upper() == "RU"
    x0, y0, x1, y1 = box
    clat, clon, _ = frame.enu_to_geodetic((x0 + x1) * 0.5, (y0 + y1) * 0.5, 0.0)
    la, lo = float(clat), float(clon)
    # Fast bbox reject before touching country_bands.bin (Kaliningrad 19.6E .. Chukotka 169W).
    if not (41.0 <= la <= 82.5 and (lo >= 19.5 or lo <= -168.5)):
        return False
    cc = countrybounds.bundled().at(la, lo)
    if cc is not None:
        return cc == "RU"
    # Fallback when country_bands.bin is absent (e.g. offline unit tests):
    # keep the explicit SPb pilot bounds active.
    bounds = catalogue()["bounds"]
    if bounds is None:
        return False
    south, west, north, east = bounds
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x1, x0]),
                                        np.array([y0, y0, y1, y1]), np.zeros(4))
    return not (float(np.max(lat)) < south or float(np.min(lat)) > north
                or float(np.max(lon)) < west or float(np.min(lon)) > east)


def cache_key(frame, box, country=None):
    """An asset/catalogue key only for tiles in Russia; no effect elsewhere."""
    if not ON:
        return ()
    if not _in_russia(frame, box, country=country):
        return ()
    sig = signature()
    return (("ruhouses", sig),) if sig is not None else ()


def osm_id(record):
    s = str(record or "").split("@", 1)[0]
    return s if s[:1] in {"w", "r"} and s[1:].isdigit() else None


def normalize_series(value):
    """Normalize an OSM design:ref / design:code:SPb string to uppercase ASCII."""
    s = str(value or "").strip().upper().translate(_CYR_TO_LAT)
    s = re.sub(r"\s+", "", s)
    return s


def matches_khrushchevka_tags(tags):
    """True when OSM tags explicitly identify a 5-storey panel khrushchevka."""
    if not isinstance(tags, dict) or not tags:
        return False
    levels = tags.get("building:levels")
    if levels is not None:
        try:
            lv = float(str(levels).strip().replace(",", "."))
            if np.isfinite(lv) and abs(lv - 5.0) > 0.1:
                return False
        except (TypeError, ValueError):
            pass
    roof = str(tags.get("roof:shape") or "").strip().lower()
    if roof and roof in _PITCHED_ROOFS:
        return False
    mat = str(tags.get("building:material") or "").strip().lower()
    if mat and mat in _NON_PANEL_MATERIALS:
        return False
    for field in ("design:ref", "design:code:SPb"):
        raw = tags.get(field)
        if not raw:
            continue
        # Handle semicolon-separated multi-values in OSM (e.g. "1ЛГ-507;1ЛГ-507-7").
        for part in str(raw).split(";"):
            norm = normalize_series(part)
            if norm and _PANEL_SERIES_RE.match(norm):
                return True
    return False


_KEEP_TAGS = (
    "design:ref", "design:code:SPb", "building:levels",
    "roof:shape", "building:material", "addr:street", "addr:housenumber",
)


def _read_disk_tag(cache_root, kind, ident, now, fresh_only):
    target = cache_root / kind / f"{ident}.json"
    try:
        st = target.stat()
        if fresh_only and (now - st.st_mtime) > TAGS_TTL_S:
            return None
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_disk_tag(cache_root, kind, ident, tags):
    folder = cache_root / kind
    try:
        folder.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(tags, stream, ensure_ascii=False)
            os.replace(tmp, folder / f"{ident}.json")
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except OSError:
        pass


def _is_not_found(exc):
    code = getattr(exc, "code", None) or getattr(exc, "status", None)
    if code == 404:
        return True
    msg = str(exc)
    return "404" in msg and ("Not Found" in msg or "HTTP Error 404" in msg or "status 404" in msg)


def _fetch_batch(fetcher, cache_root, kind, batch):
    """Fetch one batch of OSM way/relation tags; bisect on 404 for deleted IDs."""
    url = f"https://api.openstreetmap.org/api/0.6/{kind}s.json?{kind}s=" + ",".join(map(str, batch))
    try:
        body = fetcher.get(url, kind="demand", lane="ru-houses").body
    except CancelledError:
        raise
    except Exception as exc:
        if _is_not_found(exc):
            if len(batch) == 1:
                ident = batch[0]
                _write_disk_tag(cache_root, kind, ident, {})
                return {ident: {}}
            mid = len(batch) // 2
            left = _fetch_batch(fetcher, cache_root, kind, batch[:mid])
            right = _fetch_batch(fetcher, cache_root, kind, batch[mid:])
            left.update(right)
            return left
        raise
    elements = json.loads(body).get("elements", [])
    found = {}
    for el in elements:
        if el.get("type") != kind:
            continue
        ident = int(el["id"])
        raw_tags = el.get("tags") or {}
        found[ident] = {k: raw_tags[k] for k in _KEEP_TAGS if k in raw_tags}
    for ident in batch:
        tags = found.get(ident, {})
        found[ident] = tags
        _write_disk_tag(cache_root, kind, ident, tags)
    return found


def fetch_osm_tags(md, keys):
    """Return {osm_key: tags_dict} for candidate OSM keys, using RAM + disk cache."""
    global _FAILED_UNTIL
    if not keys or md is None:
        return {}
    fetcher = getattr(md, "fetcher", None)
    cache_dir = getattr(md, "cache_dir", None)
    if fetcher is None or not cache_dir:
        return {}
    cache_root = Path(cache_dir) / TAGS_CACHE_DIR
    now = time.time()
    result = {}
    missing_by_kind = {"way": [], "relation": []}
    stale = {}

    with _MEM_LOCK:
        for key in keys:
            cached = _MEM_TAGS.get(key)
            if cached is not None:
                result[key] = cached

    for key in keys:
        if key in result:
            continue
        kind = "way" if key[0] == "w" else "relation"
        ident = int(key[1:])
        disk = _read_disk_tag(cache_root, kind, ident, now, fresh_only=True)
        if disk is not None:
            result[key] = disk
            with _MEM_LOCK:
                _MEM_TAGS[key] = disk
        else:
            old = _read_disk_tag(cache_root, kind, ident, now, fresh_only=False)
            if old is not None:
                stale[key] = old
            missing_by_kind[kind].append(ident)

    if not missing_by_kind["way"] and not missing_by_kind["relation"]:
        return result

    if time.monotonic() < _FAILED_UNTIL:
        result.update(stale)
        return result

    for kind, idents in missing_by_kind.items():
        if not idents:
            continue
        prefix = "w" if kind == "way" else "r"
        idents = sorted(set(idents))
        for start in range(0, len(idents), TAGS_BATCH):
            batch = idents[start:start + TAGS_BATCH]
            try:
                with netfetch.stale_ok(all(f"{prefix}{i}" in stale for i in batch)):
                    got = _fetch_batch(fetcher, cache_root, kind, batch)
                with _MEM_LOCK:
                    for ident, tags in got.items():
                        k = f"{prefix}{ident}"
                        _MEM_TAGS[k] = tags
                        result[k] = tags
            except CancelledError:
                raise
            except Exception as exc:
                _FAILED_UNTIL = time.monotonic() + TAGS_RETRY_S
                log.debug("ruhouses OSM tag fetch failed (%s): %s", kind, exc)
                for ident in batch:
                    k = f"{prefix}{ident}"
                    if k in stale:
                        result[k] = stale[k]
                break

    return result


def _entry_from_ring(key, ring, box, data, address, min_len, max_len, min_fill):
    import buildings
    x0, y0, x1, y1 = box
    if ring is None or ring[:, 0].max() < x0 or ring[:, 0].min() >= x1 \
            or ring[:, 1].max() < y0 or ring[:, 1].min() >= y1:
        return None
    centre, axis, hl, hw = buildings.oriented_box(ring)
    axis = np.asarray(axis, np.float64)
    # A consistent direction across frames and map reads.
    if axis[1] < 0 or (abs(axis[1]) < 1e-12 and axis[0] < 0):
        axis = -axis
    length, width = 2 * float(hl), 2 * float(hw)
    if length <= 0 or width <= 0:
        return None
    fill = abs(buildings._area2(ring)) / (2 * length * width)
    if not (min_len <= length <= max_len and 9.0 <= width <= 16.0 and fill >= min_fill):
        return None
    count = max(1, int(math.floor(length / data["section_length_m"] + 0.5)))
    offsets = (np.arange(count) + 0.5) * (length / count) - length / 2
    centres = centre + offsets[:, None] * axis
    indices = np.flatnonzero((centres[:, 0] >= x0) & (centres[:, 0] < x1)
                             & (centres[:, 1] >= y0) & (centres[:, 1] < y1)).tolist()
    suffix = "_".join(map(str, indices)) if indices else "edge"
    return {"id": f"{PREFIX}{key}_{suffix}", "source": "ruhouse", "osm": key,
            "address": address, "xy": [float(v) for v in centre],
            "axis": axis.tolist(), "length": length, "width": width,
            "count": count, "indices": indices}


def custom_entries(frame, box, layers, md=None):
    """Custom building slices from the pilot whitelist and known RU panel series."""
    if not cache_key(frame, box):
        return []
    import buildings

    data = catalogue()
    by_osm = data["by_osm"]
    pilot_found = set()
    candidates = {}  # key -> ring (ENU)
    x0, y0, x1, y1 = box

    for f in layers:
        if f is None or not len(f):
            continue
        attrs = f.attrs
        src = attrs.get("src_record")
        if src is None:
            continue
        cls_arr = attrs.get("class")
        floors_arr = attrs.get("num_floors")
        roof_arr = attrs.get("roof_shape")
        has_parts_fn = hasattr(f, "parts")

        # Fast spatial prefilter when real mapgeom.Features is passed.
        if isinstance(f, mapgeom.Features):
            bb = f.boxes(frame)
            touch = (bb[:, 2] >= x0) & (bb[:, 0] < x1) & (bb[:, 3] >= y0) & (bb[:, 1] < y1)
            rows = np.flatnonzero(touch).tolist()
        else:
            rows = range(len(src))

        for i in rows:
            key = osm_id(src[i])
            if key is None:
                continue
            if cls_arr is not None and str(cls_arr[i] or "").lower() not in _ALLOWED_CLASSES:
                continue
            is_pilot = key in by_osm
            if floors_arr is not None and floors_arr[i] is not None:
                try:
                    fv = float(floors_arr[i])
                    if np.isfinite(fv) and abs(fv - 5.0) > 0.1:
                        continue
                    if not is_pilot and not np.isfinite(fv):
                        continue
                except (TypeError, ValueError):
                    continue
            elif not is_pilot:
                continue

            if is_pilot:
                pilot_found.add(key)
                continue

            if key in candidates or not has_parts_fn or md is None:
                continue
            if roof_arr is not None:
                rshape = str(roof_arr[i] or "").strip().lower()
                if rshape and rshape in _PITCHED_ROOFS:
                    continue
            parts = f.parts(i)
            if not parts or not parts[0]:
                continue
            outer = np.asarray(parts[0][0], np.float64)
            if len(outer) < 4:
                continue
            e, n = mapgeom.enu_xy(f, frame, outer)
            ring = buildings.clean_ring(np.c_[e, n])
            if ring is None or ring[:, 0].max() < x0 or ring[:, 0].min() >= x1 \
                    or ring[:, 1].max() < y0 or ring[:, 1].min() >= y1:
                continue
            _, _, hl, hw = buildings.oriented_box(ring)
            length, width = 2 * float(hl), 2 * float(hw)
            if not (34.0 <= length <= 185.0 and 9.0 <= width <= 16.0):
                continue
            fill = abs(buildings._area2(ring)) / (2 * length * width)
            if fill < 0.90:
                continue
            candidates[key] = ring

    out = []
    for key in sorted(pilot_found):
        row = by_osm[key]
        ll = np.asarray(row["ring"], np.float64)
        x, y, _ = frame.geodetic_to_enu(ll[:, 1], ll[:, 0], np.zeros(len(ll)))
        ring = buildings.clean_ring(np.c_[x, y])
        entry = _entry_from_ring(key, ring, box, data, row["address"], 60.0, 180.0, 0.94)
        if entry is not None:
            out.append(entry)

    if candidates:
        tags_map = fetch_osm_tags(md, sorted(candidates))
        for key in sorted(candidates):
            tags = tags_map.get(key)
            if not matches_khrushchevka_tags(tags):
                continue
            street = tags.get("addr:street") or ""
            house = tags.get("addr:housenumber") or ""
            series = tags.get("design:ref") or tags.get("design:code:SPb") or ""
            addr = f"{street}, {house}".strip(", ") or key
            if series:
                addr = f"{addr} ({series})"
            entry = _entry_from_ring(key, candidates[key], box, data, addr, 34.0, 185.0, 0.90)
            if entry is not None:
                out.append(entry)

    return out


@functools.lru_cache(maxsize=4)
def _mesh(path, size, mtime):
    import threedmr
    return threedmr.gltf_mesh(Path(path).read_bytes(), model_id="ru_khrushchevka_section",
                              trust_sidedness=True)


def section_mesh(c):
    """One vectorized mesh for this tile's sections; materials/UVs stay shared."""
    p = asset_path()
    st = p.stat()
    positions, uvs, tris, normals, textures, tm = _mesh(str(p), st.st_size, st.st_mtime_ns)
    data = catalogue()
    scale = np.array([c["length"] / c["count"] / data["section_length_m"],
                      c["width"] / data["body_depth_m"], 1.0])
    indices = np.asarray(c["indices"], np.int64)
    offsets = (indices + 0.5) * c["length"] / c["count"] - c["length"] / 2
    pos = np.asarray(positions, np.float64)[None, :, :] * scale
    pos = np.broadcast_to(pos, (len(indices), len(positions), 3)).copy()
    pos[:, :, 0] += offsets[:, None]
    u = np.asarray(c["axis"], np.float64)
    v = np.array([-u[1], u[0]])
    xy = pos[:, :, :1] * u + pos[:, :, 1:2] * v
    pos[:, :, :2] = xy
    nrm = np.asarray(normals, np.float64) / scale
    nrm /= np.maximum(dnp.norm(nrm, axis=1, keepdims=True), 1e-12)
    nrm[:, :2] = nrm[:, :1] * u + nrm[:, 1:2] * v
    # The supplied section has closed ends and a parapet at each end. Keep those
    # only at the ends of the whole house, including when a join crosses a tile.
    source = np.asarray(positions, np.float64)[np.asarray(tris, np.int64)]
    high = source[:, :, 2].min(1) >= 14.25
    left = (source[:, :, 0].max(1) < -8.7) & high
    right = (source[:, :, 0].min(1) > 8.7) & high
    left |= np.abs(source[:, :, 0] + 9.0).max(1) < 1e-4
    right |= np.abs(source[:, :, 0] - 9.0).max(1) < 1e-4
    triangles, materials = [], []
    for local, section in enumerate(indices):
        keep = ~((left & (section > 0)) | (right & (section < c["count"] - 1)))
        triangles.append(np.asarray(tris, np.int64)[keep] + local * len(positions))
        materials.append(np.asarray(tm)[keep])
    vertices = pos.reshape(-1, 3)
    coords, normal = np.tile(uvs, (len(indices), 1)), np.tile(nrm, (len(indices), 1))
    if not len(indices):
        return vertices, coords, np.empty((0, 3), np.int64), normal, textures, np.empty(0, np.int64)
    triangles, materials = np.concatenate(triangles), np.concatenate(materials)
    joins = indices[indices < c["count"] - 1]
    if len(joins):
        # Fill the roof exposed by removing an internal parapet. Use the roof's
        # own atlas sample; the strip is only 0.47 m wide before fitting.
        roof = (np.ptp(source[:, :, 2], axis=1) < 1e-4) & (np.abs(source[:, 0, 2] - 14.52) < 1e-3)
        a, b = source[:, 1, :2] - source[:, 0, :2], source[:, 2, :2] - source[:, 0, :2]
        areas = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        ti = int(np.argmax(np.where(roof, areas, -1.0)))
        sample = np.asarray(uvs)[np.asarray(tris)[ti]].mean(0)
        bases = (joins + 1) * c["length"] / c["count"] - c["length"] / 2
        quad = np.array([[-0.235, -4.525, 14.52], [0.235, -4.525, 14.52],
                         [0.235, 4.525, 14.52], [-0.235, 4.525, 14.52]])
        fill = np.broadcast_to(quad, (len(joins), 4, 3)).copy()
        fill[:, :, 0] = fill[:, :, 0] * scale[0] + bases[:, None]
        fill[:, :, 1] *= scale[1]
        fill[:, :, :2] = fill[:, :, :1] * u + fill[:, :, 1:2] * v
        ft = np.array([[0, 1, 2], [0, 2, 3]])[None, :, :] + (len(vertices) + np.arange(len(joins)) * 4)[:, None, None]
        vertices = np.concatenate((vertices, fill.reshape(-1, 3)))
        coords = np.concatenate((coords, np.tile(sample, (len(joins) * 4, 1))))
        normal = np.concatenate((normal, np.tile([0.0, 0.0, 1.0], (len(joins) * 4, 1))))
        triangles = np.concatenate((triangles, ft.reshape(-1, 3)))
        materials = np.concatenate((materials, np.full(len(joins) * 2, tm[ti], np.int64)))
    return vertices, coords, triangles, normal, textures, materials


def bake(frame, c, ground, out_dir, vfs_dir):
    """Write render-only CDAE slices with a shared texture/material set."""
    import buildings
    import cdae
    import staging
    import threedmr

    lat, lon, _ = frame.enu_to_geodetic(np.array([c["xy"][0]]), np.array([c["xy"][1]]), np.zeros(1))
    gz = float(np.asarray(ground(lat, lon))[0]) - 0.2
    if not np.isfinite(gz):
        raise ValueError("non-finite ground under the pilot building")
    c["ground_z"] = gz
    # Even a sliver without a section centre validates the asset before suppressing a stub.
    pos, uvs, tris, nrm, textures, tm = section_mesh(c)
    if not len(tris):
        return []
    cache = Path(out_dir).parent / "threedmr_cache"
    cache.mkdir(parents=True, exist_ok=True)
    user_dir = Path(out_dir).parent.parent.parent
    texture_vfs = vfs_dir.rsplit("/", 1)[0] + "/threedmr_cache"
    digest = signature()[2][:16]
    materials = []
    for i, t in enumerate(textures):
        material = f"bne_ru_house_{digest}_{i}"
        png = buildings._tex_to_png(t[0], t[1])
        name = "ru_house_" + hashlib.sha256(png).hexdigest()[:24] + ".png" if png else None
        if name and not (cache / name).is_file():
            dest = str(cache / name)
            tmp = staging.tmp_for(dest)
            Path(tmp).write_bytes(png)
            staging.replace(tmp, dest)
        threedmr.update_materials(str(user_dir), material, f"{texture_vfs}/{name}" if name else None,
                                 t[2], t[3], t[4], double_sided=bool(t[5]))
        materials.append(material)
    pieces = threedmr.split_mesh(pos, tris, uvs, nrm, tm, limit=threedmr.SPLIT_VERTEX_LIMIT)
    out = []
    for i, part in enumerate(pieces):
        name = f"{c['id']}_{i}.cdae"
        cdae.write(os.path.join(out_dir, name), part["positions"], part["tris"],
                   normals=part["normals"], uvs=part["uvs"], material=materials,
                   tri_materials=part["tri_materials"], object_name=materials[0], close=False)
        out.append({"shape": f"{vfs_dir}/{name}", "pos": [*c["xy"], gz], "col": False})
    log.info("%s: %s, sections %s/%d", c["osm"], c["address"], c["indices"], c["count"])
    return out


def split_items(items, custom, radii, x0, y0):
    """Separate replaced visuals and retain lightweight, correctly sized wall colliders."""
    import buildings
    placed = {r[0] for r in radii}
    replacements = [c for c in custom or () if c.get("source") == "ruhouse" and c["id"] in placed]
    kept, collision = [], []
    for item in items:
        spec, low, high = item
        ring = np.asarray(spec.ring, np.float64) + [x0, y0]
        match = None
        for c in replacements:
            u = np.asarray(c["axis"])
            v = np.array([-u[1], u[0]])
            delta = ring - c["xy"]
            if (np.abs((delta * u).sum(1)).max() <= c["length"] / 2 + 1.5
                    and np.abs((delta * v).sum(1)).max() <= c["width"] / 2 + 1.5):
                match = c
                break
        if match is None or (spec.min_h or 0) > 0.5:
            kept.append(item)
        else:
            proxy = buildings._spec_copy(spec, height=catalogue()["height_m"], roof="flat", floors=5)
            collision.append((proxy, match["ground_z"], match["ground_z"]))
    ordinary = [r for r in radii if not str(r[0]).startswith(PREFIX)]
    return kept, collision, ordinary
