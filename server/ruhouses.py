"""An explicit pilot of fifteen five-storey blocks in Saint Petersburg.

Only the OSM ways in data/ru_houses_pilot.json can use the supplied GLB. The
catalogue's complete outlines make section placement independent of map-cell
clipping and tile order. Each section belongs to one road tile; replacement
footprints reach every intersected tile. The normal buildings remain the fallback
when the asset cannot be baked. Their lean wall colliders stay in use.
"""
import functools
import hashlib
import json
import logging
import math
import os
from pathlib import Path

import numpy as np

import dnp

log = logging.getLogger("earthd.ruhouses")
ON = os.environ.get("BNE_RU_HOUSES", "1").lower() not in {"0", "off", "false"}
VERSION = 1
PREFIX = "ru_khrush_"
HERE = Path(__file__).resolve().parent
CATALOGUE = HERE / "data" / "ru_houses_pilot.json"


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


def cache_key(frame, box):
    """An asset/catalogue key only for tiles meeting the pilot; no effect elsewhere."""
    if not ON:
        return ()
    bounds = catalogue()["bounds"]
    if bounds is None:
        return ()
    south, west, north, east = bounds
    x0, y0, x1, y1 = box
    lat, lon, _ = frame.enu_to_geodetic(np.array([x0, x1, x1, x0]),
                                     np.array([y0, y0, y1, y1]), np.zeros(4))
    if float(np.max(lat)) < south or float(np.min(lat)) > north \
            or float(np.max(lon)) < west or float(np.min(lon)) > east:
        return ()
    sig = signature()
    return (("ruhouses", sig),) if sig is not None else ()


def osm_id(record):
    s = str(record or "").split("@", 1)[0]
    return s if s[:1] in {"w", "r"} and s[1:].isdigit() else None


def custom_entries(frame, box, layers):
    """Custom building slices from the whitelist, checked against the loaded map."""
    if not cache_key(frame, box):
        return []
    import buildings

    data = catalogue()
    found = set()
    for f in layers:
        if f is None:
            continue
        src = f.attrs.get("src_record")
        if src is None:
            continue
        for i, record in enumerate(src):
            key = osm_id(record)
            if key not in data["by_osm"]:
                continue
            cls = f.attrs.get("class")
            if cls is not None and str(cls[i] or "").lower() not in {
                    "", "yes", "building", "residential", "apartments"}:
                continue
            floors = f.attrs.get("num_floors")
            if floors is not None and floors[i] is not None:
                try:
                    if np.isfinite(float(floors[i])) and abs(float(floors[i]) - 5.0) > 0.1:
                        continue
                except (TypeError, ValueError):
                    continue
            found.add(key)
    out = []
    x0, y0, x1, y1 = box
    for key in sorted(found):
        row = data["by_osm"][key]
        ll = np.asarray(row["ring"], np.float64)
        x, y, _ = frame.geodetic_to_enu(ll[:, 1], ll[:, 0], np.zeros(len(ll)))
        ring = buildings.clean_ring(np.c_[x, y])
        if ring is None or ring[:, 0].max() < x0 or ring[:, 0].min() >= x1 \
                or ring[:, 1].max() < y0 or ring[:, 1].min() >= y1:
            continue
        centre, axis, hl, hw = buildings.oriented_box(ring)
        axis = np.asarray(axis, np.float64)
        # A consistent direction across frames and map reads.
        if axis[1] < 0 or (abs(axis[1]) < 1e-12 and axis[0] < 0):
            axis = -axis
        length, width = 2 * float(hl), 2 * float(hw)
        fill = abs(buildings._area2(ring)) / (2 * length * width)
        if not (60 <= length <= 180 and 9 <= width <= 16 and fill >= 0.94):
            continue
        count = max(1, int(math.floor(length / data["section_length_m"] + 0.5)))
        offsets = (np.arange(count) + 0.5) * (length / count) - length / 2
        centres = centre + offsets[:, None] * axis
        indices = np.flatnonzero((centres[:, 0] >= x0) & (centres[:, 0] < x1)
                                 & (centres[:, 1] >= y0) & (centres[:, 1] < y1)).tolist()
        suffix = "_".join(map(str, indices)) if indices else "edge"
        out.append({"id": f"{PREFIX}{key}_{suffix}", "source": "ruhouse", "osm": key,
                    "address": row["address"], "xy": [float(v) for v in centre],
                    "axis": axis.tolist(), "length": length, "width": width,
                    "count": count, "indices": indices})
    return out


@functools.lru_cache(maxsize=4)
def _mesh(path, size, mtime):
    import threedmr
    return threedmr.gltf_mesh(Path(path).read_bytes(), model_id="ru_khrushchevka_section")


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
