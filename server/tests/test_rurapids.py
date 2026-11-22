"""rurapids: rapids' water areas (OSM water=rapids, Overture's plain "water") are given the river's subtype and class."""
import json
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import rurapids  # noqa: E402
import seacarve  # noqa: E402


class Feats(SimpleNamespace):
    def __len__(self):
        return len(self.kind)


def feats(rows):
    """rows: (kind, subtype, class, tags dict or None)."""
    return Feats(kind=np.array([r[0] for r in rows], np.uint8),
                 attrs={"subtype": np.array([r[1] for r in rows], object),
                        "class": np.array([r[2] for r in rows], object),
                        "tags": np.array([json.dumps(r[3]) if r[3] is not None else "" for r in rows], object)})


class RapidsTest(unittest.TestCase):
    def test_rapids_areas_are_rivers(self):
        f = rurapids.apply(feats([
            (3, "water", "water", {"natural": "water", "water": "rapids", "rapids": "3"}),
            (3, "lake", "lake", {"natural": "water", "water": "lake"}),
            (3, "water", "water", {"natural": "water"}),
            (2, "water", "water", {"water": "rapids"}),          # (a line: not an area)
        ]))
        self.assertEqual(list(f.attrs["subtype"]), ["river", "lake", "water", "water"])
        self.assertEqual(list(f.attrs["class"]), ["river", "lake", "water", "water"])
        rows = seacarve.SeaCarver._river_rows(f)
        self.assertEqual(list(rows), [0], "seacarve takes the rapid for a river")
        self.assertNotIn(0, list(seacarve.SeaCarver._lake_rows(f)), "... and no longer for a lake")

    def test_layer_without_tags_untouched(self):
        f = Feats(kind=np.array([3], np.uint8), attrs={"subtype": np.array(["water"], object)})
        self.assertIs(rurapids.apply(f), f)
        self.assertEqual(f.attrs["subtype"][0], "water")

    def test_seacarve_folder_keyed(self):
        self.assertTrue(str(seacarve.VERSION).endswith(rurapids.TAG))


if __name__ == "__main__":
    unittest.main()
