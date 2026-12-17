"""The ground photo round buildings painted from their footprints (BeamNG.Earth-RU).

Where the only imagery is Sentinel-2 (10 m: Russia, much of the world), the ground photo under a town is a blur of
roofs, courtyards and streets: the buildings, drawn from their exact OpenStreetMap outlines, stand on light roof-coloured
smears that do not match them, and a courtyard reads as roof. The footprints are what the photo should agree with, so
the ground round them is painted from them, in the photo's own pavement tone (surface.photo_pads' painter, as the
parking lots and the roads):

- the apron: APRON_M round every wall (a pavement, the blind area) paved;
- the courtyards: ground enclosed by buildings (closed across passages up to PASSAGE_M wide, as the arches of a city
  block) paved when the yard is small (YARD_MAX_M2: a well courtyard; a block's garden keeps its photo);
- the photo's greenery (lawns, trees in a yard) never paved;
- a contact shadow: the ground AO_M out from the walls darkened, softly, so the buildings sit on it.

surface.paint_square calls photo_built under the roads (they paint over it). BNE_BUILT_GROUND=0 turns it off.

    rgb = photo_built(rgb, frame, x0, y0, size, buildings_feats_list)
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    from scipy.ndimage import distance_transform_edt as _edt
except ImportError:
    _edt = None

ON = os.environ.get("BNE_BUILT_GROUND", "1") != "0"
APRON_M = 2.5
PASSAGE_M = 4.0                 # gaps between buildings up to this wide closed when looking for enclosed yards
YARD_MAX_M2 = 1500.0            # enclosed yards up to this area are paved (a well courtyard; a block garden is not)
# The paving's tone (surface.PHOTO_ROAD_TONE's row): mostly the flat pavement grey, a little of the photo's own (its pixels
# by a wall are the roof's): a low share and saturation cap, no light band
GROUND_TONE = (55.0, 125.0, 0.05, 0.3, 12.0, 215.0, 0.0, 0.0, 0.0, 4.0)
GREEN = 12                      # 2 G - R - B at least: the photo's greenery (lawns, trees), left as it is
YARD_GRID_M = 2.0               # the yards are found on a grid this coarse (m per cell)
AO_M = 3.0
AO_DARK = 0.72                  # the ground right at a wall: this much of its brightness
SKIP_CLASSES = {"roof", "carport", "canopy"}    # open structures: the ground under them shows
# Countries with high-res national/regional aerial orthophotos in BeamNG.Earth: never paint flat building ground
# over their 15-60 cm photos (keeps crisp aerial yards/driveways and preserves the native Rust finish_far_photo path).
ORTHO_COUNTRIES = frozenset({
    "US", "CA", "GB", "IE", "FR", "DE", "NL", "BE", "LU", "CH", "AT", "ES", "PT", "IT",
    "PL", "CZ", "SK", "DK", "SE", "NO", "FI", "EE", "LV", "LT", "SI", "HR", "HU", "RO",
    "BG", "GR", "JP", "AU", "NZ", "KR", "TW", "HK", "SG",
})


def allowed(frame, x0, y0, size, imagery=None):
    """Whether building-ground painting should run on this square (only where imagery is coarse, e.g. Sentinel-2)."""
    if not ON:
        return False
    cx, cy = x0 + size * 0.5, y0 + size * 0.5
    lat, lon, _ = frame.enu_to_geodetic(np.array([cx]), np.array([cy]), np.zeros(1))
    la, lo = float(lat[0]), float(lon[0])
    if imagery is not None and hasattr(imagery, "sharp_zoom"):
        try:
            if imagery.sharp_zoom(la, lo) > 14:
                return False
        except Exception:
            pass
    try:
        import countrybounds
        cc = countrybounds.bundled().at(la, lo)
        if cc is not None and cc in ORTHO_COUNTRIES:
            return False
    except Exception:
        pass
    return True


class BuildingPaint:
    """OSM vector ground (parks, lawns, yards, playgrounds, building aprons) before the native road layers."""

    def __init__(self, layers, frame, x0, y0, size, buildings, lots=(), land=()):
        self.layers = layers
        self.area = (frame, x0, y0, size)
        self.buildings = buildings
        self.lots = lots
        self.land = land

    def paint(self, rgb):
        return self.layers.paint(photo_built(rgb, *self.area, self.buildings, self.lots, self.land))


# OSM land_use / land polygon categories painted over coarse Sentinel-2 (10 m) imagery in back-to-front order:
# (target RGB, blend weight, micro-grain amplitude in 8-bit units, soft edge m).
LAND_STYLES = (
    ("forest",     (66.0, 80.0, 54.0),   0.42, 6.0, 0.8),
    ("industrial", (116.0, 114.0, 108.0), 0.48, 7.0, 0.6),
    ("lawn",       (86.0, 106.0, 64.0),  0.54, 6.0, 0.5),
    ("sand",       (176.0, 164.0, 136.0), 0.58, 6.0, 0.6),
    ("pitch",      (78.0, 112.0, 60.0),  0.62, 5.0, 0.35),
    ("court",      (138.0, 92.0, 78.0),  0.62, 4.0, 0.35),
    ("playground", (142.0, 122.0, 98.0), 0.62, 5.0, 0.35),
)
_FOREST_CLASSES = frozenset({"forest", "wood"})
_INDUSTRIAL_CLASSES = frozenset({"garages", "industrial", "construction", "brownfield", "railway", "landfill", "quarry"})
_LAWN_CLASSES = frozenset({
    "grass", "park", "garden", "meadow", "village_green", "recreation_ground",
    "cemetery", "greenfield", "flowerbed", "allotments", "grassland", "heath",
})
_SAND_CLASSES = frozenset({"beach", "sand", "dune"})
_PITCH_CLASSES = frozenset({"pitch", "track", "sports_centre", "stadium"})
_COURT_TOKENS = ("basketball", "tennis", "volleyball", "tartan", "rubber", "asphalt", "acrylic", "clay")
_UNPAVED_KEEP = frozenset({"forest", "lawn", "sand", "pitch", "court", "playground"})


def _land_kind(cls_val, sub_val, tags_val):
    """Map an Overture land_use / land feature's class/subtype/tags to a LAND_STYLES key, or None."""
    c = str(cls_val or "").strip().lower()
    s = str(sub_val or "").strip().lower()
    if c == "playground":
        return "playground"
    if c in _PITCH_CLASSES:
        t = str(tags_val or "").lower()
        if t and any(tok in t for tok in _COURT_TOKENS):
            return "court"
        return "pitch"
    if c in _SAND_CLASSES:
        return "sand"
    if c in _LAWN_CLASSES or s in ("park", "horticulture"):
        return "lawn"
    if c in _INDUSTRIAL_CLASSES or s == "industrial":
        return "industrial"
    if c in _FOREST_CLASSES or s == "forest":
        return "forest"
    return None


def land_pads(feats_list):
    """Group polygon outer rings from Overture land_use / land layers by LAND_STYLES category."""
    groups = {}
    for feats in feats_list or ():
        if feats is None or len(feats) == 0:
            continue
        kind = np.asarray(feats.kind)
        cls_col = feats.attrs.get("class")
        sub_col = feats.attrs.get("subtype")
        tags_col = feats.attrs.get("tags")
        if cls_col is None and sub_col is None:
            continue
        for i in np.flatnonzero(kind == 3).tolist():
            cat = _land_kind(
                cls_col[i] if cls_col is not None else None,
                sub_col[i] if sub_col is not None else None,
                tags_col[i] if tags_col is not None else None,
            )
            if cat is None:
                continue
            bucket = groups.setdefault(cat, [])
            for part in feats.parts(i):
                if not part or len(part[0]) < 3:
                    continue
                ring = np.asarray(part[0], np.float64)
                bucket.append((ring[:, 1], ring[:, 0]))
    return groups


def _hash_noise_2d(gx, gy):
    """Deterministic zero-mean value noise in [-1, 1] for integer 2D grid coordinates (seamless across tiles)."""
    h = (gx.astype(np.uint32) * np.uint32(374761393)) ^ (gy.astype(np.uint32) * np.uint32(668265263))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    h = h ^ (h >> np.uint32(16))
    return (h & np.uint32(0xFFFF)).astype(np.float32) * np.float32(2.0 / 65535.0) - np.float32(1.0)


def _world_grain_strip(x0, y0, size, h, w, y_start, y_end, cell_m):
    """Seamless bilinear value noise in [-1, 1] for rows [y_start:y_end] at world spacing cell_m."""
    px_m = size / float(w)
    wx = (x0 + (np.arange(w, dtype=np.float64) + 0.5) * px_m) / cell_m
    wy = (y0 + size - (np.arange(y_start, y_end, dtype=np.float64) + 0.5) * px_m) / cell_m
    gx0 = np.floor(wx).astype(np.int64)
    gy0 = np.floor(wy).astype(np.int64)
    fx = (wx - gx0).astype(np.float32)[None, :]
    fy = (wy - gy0).astype(np.float32)[:, None]
    n00 = _hash_noise_2d(gx0[None, :], gy0[:, None])
    n10 = _hash_noise_2d(gx0[None, :] + 1, gy0[:, None])
    n01 = _hash_noise_2d(gx0[None, :], gy0[:, None] + 1)
    n11 = _hash_noise_2d(gx0[None, :] + 1, gy0[:, None] + 1)
    return (n00 * (1.0 - fx) + n10 * fx) * (1.0 - fy) + (n01 * (1.0 - fx) + n11 * fx) * fy


LAND_MAX_PX = 1024              # rasterise OSM land polygons at <= 1024 px (~1 m/px, 10x sharper than Sentinel-2, 16x faster at 4K)


def photo_land(rgb, frame, x0, y0, size, land_feats):
    """Paint crisp OSM land_use/land polygons (parks, lawns, playgrounds, pitches, beaches, industrial yards) with
    seamless micro-grain over coarse Sentinel-2 imagery. Returns (rgb_u8, unpaved_keep_mask_bool_or_None)."""
    if not ON or rgb is None or not land_feats:
        return rgb, None
    groups = land_pads(land_feats)
    if not groups:
        return rgb, None
    import surface
    h, w = rgb.shape[:2]
    # Rasterise and composite all 7 OSM land categories on a compact grid (<= 1024 px, ~1 m/px) to avoid 16x work
    # on 4096x4096 ground photos, then apply crisp micro-grain once per 256-row strip at full resolution.
    scale = max(1, (max(h, w) + LAND_MAX_PX - 1) // LAND_MAX_PX)
    lh, lw = max(1, h // scale), max(1, w // scale)
    lpx_m = size / float(lw)
    comp_rgb = np.zeros((lh, lw, 3), np.float32)
    comp_a = np.zeros((lh, lw), np.float32)
    comp_g = np.zeros((lh, lw), np.float32)
    keep_small = None
    any_cat = False
    for cat, target_rgb, weight, grain_amp, edge_m in LAND_STYLES:
        pads = groups.get(cat)
        if not pads:
            continue
        cov = surface._pads_px(frame, x0, y0, size, lw, lh, pads)
        if cov is None:
            continue
        any_cat = True
        if cat in _UNPAVED_KEEP:
            m_keep = cov >= 0.5
            keep_small = m_keep if keep_small is None else (keep_small | m_keep)
        if edge_m > 0.0 and edge_m / lpx_m >= 1.0:
            cov = soften(cov, edge_m / lpx_m)
        w_eff = cov * np.float32(weight)
        # Porter-Duff "over" compositing of target colour & grain amplitude in back-to-front order.
        cov_m = np.clip(cov, 0.0, 1.0)
        inv = 1.0 - cov_m
        comp_rgb = comp_rgb * inv[..., None] + np.array(target_rgb, np.float32) * cov_m[..., None]
        comp_a = comp_a * inv + w_eff
        comp_g = comp_g * inv + np.float32(grain_amp) * cov_m
    if not any_cat:
        return rgb, None
    # Compute seamless world micro-grain once on the compact grid (16x fewer ops at 4K, still 2 px per 2 m cell).
    grain_small = (_world_grain_strip(x0, y0, size, lh, lw, 0, lh, 2.0) * np.float32(0.6)
                   + _world_grain_strip(x0, y0, size, lh, lw, 0, lh, 6.0) * np.float32(0.4)) * comp_g
    res = np.asarray(rgb, np.uint8).copy()
    if scale > 1:
        ry = np.minimum(np.arange(h) // scale, lh - 1)
        rx = np.minimum(np.arange(w) // scale, lw - 1)
        keep_unpaved = keep_small[ry[:, None], rx[None, :]] if keep_small is not None else None
    else:
        ry = rx = None
        keep_unpaved = keep_small
    for ys in range(0, h, 256):
        ye = min(h, ys + 256)
        if scale > 1:
            rys = ry[ys:ye]
            alpha = comp_a[rys][:, rx]
            if not (alpha > 1e-3).any():
                continue
            tgt = comp_rgb[rys][:, rx]
            grn = grain_small[rys][:, rx]
        else:
            alpha = comp_a[ys:ye]
            if not (alpha > 1e-3).any():
                continue
            tgt = comp_rgb[ys:ye]
            grn = grain_small[ys:ye]
        src = res[ys:ye].astype(np.float32)
        luma = src[..., 0] * 0.299 + src[..., 1] * 0.587 + src[..., 2] * 0.114
        mod = np.clip(luma * (1.0 / 115.0), 0.72, 1.28)[..., None]
        painted = tgt * mod + grn[..., None]
        a3 = alpha[..., None]
        res[ys:ye] = np.clip(src * (1.0 - a3) + painted * a3, 0.0, 255.0).astype(np.uint8)
    return res, keep_unpaved


def building_pads(feats_list):
    """The outer rings of the buildings' footprints as (lat (k,), lon (k,)) pads (surface._pads_px's form): standing
    buildings only (not underground ones, nor open roofs and carports)."""
    pads = []
    for feats in feats_list:
        if feats is None or len(feats) == 0:
            continue
        kind = np.asarray(feats.kind)
        under = feats.attrs.get("is_underground")
        cls = feats.attrs.get("class")
        for i in np.flatnonzero(kind == 3):
            if under is not None and bool(under[i]):
                continue
            if cls is not None and str(cls[i] or "").strip().lower() in SKIP_CLASSES:
                continue
            for part in feats.parts(int(i)):
                if not part or len(part[0]) < 3:
                    continue
                ring = np.asarray(part[0], np.float64)
                pads.append((ring[:, 1], ring[:, 0]))
    return pads


def _dilate_steps(mask, steps):
    """Progressive 4/8-neighbour dilation using a single reusable padding buffer; returns snapshots at sorted steps."""
    m = np.asarray(mask, bool).copy()
    h, w = m.shape
    buf = np.zeros((h + 2, w + 2), bool)
    want = sorted(set(max(0, int(s)) for s in steps))
    out = {}
    if 0 in want:
        out[0] = m.copy()
    max_k = want[-1] if want else 0
    if m.any():
        for k in range(max_k):
            buf[1:-1, 1:-1] = m
            m |= buf[:-2, 1:-1]
            m |= buf[2:, 1:-1]
            m |= buf[1:-1, :-2]
            m |= buf[1:-1, 2:]
            if k % 2:
                m |= buf[:-2, :-2]
                m |= buf[:-2, 2:]
                m |= buf[2:, :-2]
                m |= buf[2:, 2:]
            if (k + 1) in want:
                out[k + 1] = m.copy()
    for s in want:
        if s not in out:
            out[s] = m.copy()
    return out


def dilate(mask, r):
    """mask grown by r pixels (a disc, approximated by 4- and 8-neighbour steps alternately). Pure."""
    m = np.asarray(mask, bool)
    k = max(0, int(round(r)))
    if k == 0 or not m.any():
        return m.copy()
    if k > 1 and _edt is not None:
        return _edt(~m) <= k
    return _dilate_steps(m, (k,))[k]


def enclosed(mask):
    """The pixels of ~mask that cannot be reached from the image's border without crossing mask. Pure."""
    h, w = mask.shape
    # (.copy(): an image made from an array shares its buffer, and Pillow 13's flood fill left it unchanged)
    im = Image.fromarray(np.pad(np.where(mask, 255, 0).astype(np.uint8), 1, mode="constant"), "L").copy()
    ImageDraw.floodfill(im, (0, 0), 128)
    a = np.asarray(im)[1:-1, 1:-1]
    return a == 0


def _soften_u8(a, r):
    """Blur a bool or float 0..1 mask over radius r pixels, returning uint8 0..255."""
    r = int(round(r))
    if a.dtype == np.bool_:
        u8 = a.view(np.uint8) * np.uint8(255)
    elif a.dtype == np.uint8:
        u8 = a
    else:
        u8 = np.clip(np.asarray(a, np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if r < 1:
        return u8
    im = Image.fromarray(u8, "L").filter(ImageFilter.BoxBlur(r)).filter(ImageFilter.BoxBlur(r))
    return np.asarray(im, np.uint8)


def soften(a, r):
    """A mask (0..1) blurred over radius r pixels (PIL's box blur twice: a near-Gaussian; 8-bit, plenty for a soft
    edge). Pure."""
    r_i = int(round(r))
    if r_i < 1:
        return np.asarray(a, np.float32)
    return _soften_u8(a, r_i).astype(np.float32) * (1.0 / 255.0)


def small_parts(mask, max_px):
    """The connected parts (4-neighbour) of mask with at most max_px pixels. Pure (a breadth-first walk over the
    mask's own pixels: the yards' grid is coarse, YARD_GRID_M)."""
    h, w = mask.shape
    flat = mask.ravel()
    seen = np.zeros(flat.shape, bool)
    out = np.zeros(flat.shape, bool)
    for start in np.flatnonzero(flat).tolist():
        if seen[start]:
            continue
        seen[start] = True
        part, i = [start], 0
        while i < len(part):
            p = part[i]
            i += 1
            r, c = divmod(p, w)
            for q, okq in ((p - w, r > 0), (p + w, r < h - 1), (p - 1, c > 0), (p + 1, c < w - 1)):
                if okq and flat[q] and not seen[q]:
                    seen[q] = True
                    part.append(q)
        if len(part) <= max_px:
            out[part] = True
    return out.reshape(h, w)


def masks(foot, px_m, green=None):
    """(paved coverage float 0..1, shadow factor float AO_DARK..1) for a footprint mask (bool, px_m metres a pixel);
    green: the photo's greenery (bool, the same shape), never paved. Pure."""
    foot = np.asarray(foot, bool)
    h, w = foot.shape
    r_apron = APRON_M / px_m
    r_wall = 1.0 / px_m
    r_ao = AO_M / px_m
    # Compute all three nested radii (1.0 m, 2.5 m, 3.0 m) from a single distance transform (or single progressive pass).
    if _edt is not None and foot.any():
        dist = _edt(~foot)
        apron = dist <= r_apron
        wall1 = (dist <= r_wall) if green is not None else None
        near = (dist <= r_ao) & ~foot
    else:
        ka, kw, ko = max(0, int(round(r_apron))), max(0, int(round(r_wall))), max(0, int(round(r_ao)))
        snaps = _dilate_steps(foot, (ka, kw, ko) if green is not None else (ka, ko))
        apron = snaps[ka]
        wall1 = snaps[kw] if green is not None else None
        near = snaps[ko] & ~foot
    # the yards, on a coarser grid (a block photo is 2048-4096 px)
    f = max(1, int(round(YARD_GRID_M / px_m)))
    gh, gw = -(-h // f), -(-w // f)
    small = np.zeros((gh * f, gw * f), bool)
    small[:h, :w] = foot
    small = small.reshape(gh, f, gw, f).any(axis=(1, 3))
    gpx = px_m * f
    closed = dilate(small, PASSAGE_M / 2 / gpx)
    yard = small_parts(enclosed(closed), int(YARD_MAX_M2 / (gpx * gpx)))     # courtyards; a block's garden stays
    yard = np.repeat(np.repeat(yard, f, axis=0), f, axis=1)[:h, :w]
    paved = apron | yard
    if green is not None:
        paved &= ~(green & ~wall1)                          # the photo's lawns and trees stay (not at the very wall)
    paved = soften(paved, max(1.0, 0.5 / px_m))
    shade = soften(near, r_ao / 2)
    shadow = 1.0 - (1.0 - AO_DARK) * shade * (~foot)
    return np.clip(paved, 0.0, 1.0), shadow.astype(np.float32)


def photo_built(rgb, frame, x0, y0, size, feats_list, lots_list=(), land_list=()):
    """The photo rgb (H x W x 3, row 0 north, over [x0, x0 + size]² of frame) with OSM land_use/land polygons and
    the ground round the buildings of feats_list painted from their footprints (see the module's text). Pure."""
    if not ON or rgb is None or (not feats_list and not lots_list and not land_list):
        return rgb
    import surface
    import fast
    h, w = rgb.shape[:2]
    land_feats = [f for f in (*lots_list, *land_list) if f is not None]
    rgb_u8, keep_unpaved = photo_land(rgb, frame, x0, y0, size, land_feats) if land_feats else (np.asarray(rgb, np.uint8), None)
    pads = building_pads(feats_list) if feats_list else []
    cov = surface._pads_px(frame, x0, y0, size, w, h, pads) if pads else None
    if cov is None:
        return rgb_u8
    px_m = size / float(w)
    rgb_u8 = np.asarray(rgb_u8, np.uint8)
    # Single int16 plane instead of 3-channel int16 copy (saves 2/3 peak memory on 4K tiles).
    g16 = rgb_u8[..., 1].astype(np.int16)
    g16 *= 2
    g16 -= rgb_u8[..., 0]
    g16 -= rgb_u8[..., 2]
    green = _soften_u8(g16 >= GREEN, 1.0 / px_m) > 127
    del g16
    if keep_unpaved is not None:
        green |= keep_unpaved                               # OSM lawns/parks/playgrounds inside courtyards stay unpaved
    foot = cov >= 0.5
    paved, shadow = masks(foot, px_m, green)
    # the roofs out of the tone's samples (a pink or red roof smeared round its walls tinted the pavement it was
    # sampled for): the pavement's own colour under the footprints first
    base = rgb_u8.copy()
    base[foot] = np.array(surface.PHOTO_ROAD_RGBA["paved"][:3], np.uint8)
    fast.require(231, "the ground round buildings in the photo's own pavement tone")
    radius = max(1, int(round(surface.PHOTO_TONE_RADIUS_M * w / size)))
    out = fast._ef.paint_cover_toned(np.ascontiguousarray(base, np.uint8), np.ascontiguousarray(paved, np.float32),
                                     np.array(surface.PHOTO_ROAD_RGBA["paved"], np.float32),
                                     np.array(GROUND_TONE, np.float32), radius,
                                     surface.PHOTO_TONE_SAMPLE_LUMA, surface.PHOTO_TONE_SAMPLE_SAT,
                                     surface.PHOTO_TONE_GREEN)
    # Apply contact shadow in row strips to avoid 3 x 192 MB float32 temporaries on 4096x4096 tiles.
    res = np.empty_like(out)
    for y in range(0, h, 256):
        y1 = min(h, y + 256)
        res[y:y1] = np.clip(out[y:y1].astype(np.float32) * shadow[y:y1, :, None], 0.0, 255.0).astype(np.uint8)
    return res
