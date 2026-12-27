"""Rapids mapped as water areas are a river's, not a lake's (BeamNG.Earth-RU).

OpenStreetMap maps a river's rapids as their own water areas (natural=water + water=rapids: a named rapid's whole
stretch, its standing waves one by one), and Overture hands them on as subtype / class "water", which seacarve takes for
a lake: one flat level for the whole area. A rapid falls metres along its length, so the flat level lay under most of
it (dry), and the river's line through it counted as already in water (riverlines leaves a line in tiled water out):
no water at all where the river is fastest (the Vuoksa at Losevo).

apply(feats) gives those areas the river's subtype and class (seacarve.RIVER_SUBTYPES: a level that follows the DEM, or,
where the DEM is not flat there, the river's line carved and drawn as a flowing River). Done on the water layer as it
is loaded (mapdata); a layer without tags is left as it is.
"""
import json

import numpy as np

RIVER_WATER = ("rapids",)   # OSM water=* values of a river's own areas that Overture calls plain "water"
TAG = "ru3"                 # in seacarve's folder name (ru3: smooth coarse-DEM wide rivers up to exact OSM bank)


def _rapids(tags):
    if not tags or "rapids" not in tags:
        return False
    try:
        t = json.loads(tags)
    except (TypeError, ValueError):
        return False
    return isinstance(t, dict) and str(t.get("water", "")).lower() in RIVER_WATER


def apply(feats):
    """The water layer feats with its rapids' areas as rivers (the same object, its subtype / class columns copied)."""
    try:
        a = feats.attrs
        tags, sub = a.get("tags"), a.get("subtype")
        if tags is None or sub is None or not len(feats):
            return feats
        hit = np.array([int(k) == 3 and _rapids(str(t)) for k, t in zip(feats.kind, tags)], bool)
        if not hit.any():
            return feats
        sub = np.array(sub, dtype=object)
        sub[hit] = "river"
        a["subtype"] = sub
        if "class" in a:
            cls = np.array(a["class"], dtype=object)
            cls[hit] = "river"
            a["class"] = cls
    except Exception as e:      # (never in the way of the water: the areas as they came)
        import logging
        logging.getLogger("earthd.rurapids").warning("rapids as rivers: %s: %s", type(e).__name__, e)
    return feats
