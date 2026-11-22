"""Passages through buildings are ground roads, not tunnels (BeamNG.Earth-RU).

OpenStreetMap maps a way through an archway or under a building as tunnel=building_passage, without a layer (the
building is not "over" it in the map's sense); Overture keeps only its is_tunnel flag. The road rules then built a
tunnel for every one: a portal with a stone arch on the street, the way going down into the ground and a cut or a
mound round it. A city of courtyards has hundreds of them in one map cell (Saint Petersburg's centre: ~190 service
ways and ~70 footways in a cell, none of them with a layer; its metro tunnels and subways all mapped at layers -3..-5).

apply(feats) takes the is_tunnel flag off a stretch of a roads layer's way when it is a passage: a road or path class
(not a railway or a subway), no OpenStreetMap layer and no level rule, the flagged stretch no longer than PASSAGE_MAX_M
(the flag covers part of a way: the piece under the building of a longer service road). A real road tunnel
has a layer (OSM requires one below the ground) or is longer. Done on every load of the layer (mapdata), before
anything reads its flags.
"""
import math

import numpy as np

import dmath
import dnp
import mapgeom

VERSION = "ru-passages-v1"
PASSAGE_MAX_M = 80.0                # a building is rarely deeper than this; a road tunnel is longer or has a layer
CLASSES = {"service", "footway", "path", "pedestrian", "cycleway", "steps", "living_street", "residential",
           "unclassified", "track", "alley", "driveway"}


def _length_m(feats, i):
    total = 0.0
    for p in range(feats.part_off[i], feats.part_off[i + 1]):
        for r in range(feats.ring_off[p], feats.ring_off[p + 1]):
            a, b = feats.coord_off[r], feats.coord_off[r + 1]
            ll = np.asarray(feats.lonlat[a:b], np.float64)
            if len(ll) < 2:
                continue
            kx = 111320.0 * dmath.cos(math.radians(float(ll[:, 1].mean())))
            d = np.diff(ll, axis=0) * [kx, 110574.0]
            total += float(dnp.hypot(d[:, 0], d[:, 1]).sum())
    return total


def passage_rows(feats):
    """bool (rows of the flags table,): the is_tunnel rows that are passages through buildings: a road or path class
    (not a railway or a subway), no OpenStreetMap layer and no level rule, the flagged stretch (its start .. end share
    of the way) no longer than PASSAGE_MAX_M. Pure."""
    flags = feats.rules.get("flags")
    if flags is None or not len(flags):
        return np.zeros(0, bool)
    fi = np.asarray(flags.feature)
    out = np.asarray(flags.value).astype(str) == "is_tunnel"
    if not out.any():
        return out
    cls = feats.attrs.get("class")
    layer = feats.attrs.get("osm_layer")
    lv = feats.rules.get("level")
    leveled = set(np.asarray(lv.feature).tolist()) if lv is not None and len(lv) else set()
    lengths = {}
    for k in np.flatnonzero(out).tolist():
        i = int(fi[k])
        ok = cls is not None and str(cls[i]) in CLASSES and i not in leveled
        if ok and layer is not None:
            v = layer[i]
            try:
                if v is not None and str(v) not in ("", "nan", "None") and float(v) != 0.0:
                    ok = False
            except (TypeError, ValueError):
                ok = False
        if ok:
            if i not in lengths:
                lengths[i] = _length_m(feats, i)
            ok = (float(flags.end[k]) - float(flags.start[k])) * lengths[i] <= PASSAGE_MAX_M
        out[k] = ok
    return out


def passages(feats):
    """bool (n,): the layer's ways with a passage through a building on them. Pure."""
    out = np.zeros(len(feats), bool)
    m = passage_rows(feats)
    if m.any():
        out[np.asarray(feats.rules["flags"].feature)[m]] = True
    return out


def apply(feats):
    """The layer with its passages' is_tunnel flags taken off (a new flags table; the layer otherwise as it was).
    Never fails: on any error the layer stays as it was."""
    try:
        if feats is None or not len(feats):
            return feats
        drop = passage_rows(feats)
        if not drop.any():
            return feats
        flags = feats.rules["flags"]
        fi = np.asarray(flags.feature)
        keep = ~drop
        feats.rules["flags"] = mapgeom.RuleTable(fi[keep], np.asarray(flags.value)[keep],
                                                 np.asarray(flags.start)[keep], np.asarray(flags.end)[keep])
        feats.__dict__["_ru_passages"] = int(len(np.unique(fi[drop])))
    except Exception as e:      # (a layer this does not understand: as upstream)
        import logging
        logging.getLogger("earthd.rupassages").warning("passages through buildings: %s: %s", type(e).__name__, e)
    return feats
