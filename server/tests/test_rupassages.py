"""rupassages.py: passages through buildings (tunnel=building_passage: the is_tunnel flag, no layer) are ground roads;
real tunnels (a layer, a level, a railway, a long stretch) stay tunnels (BeamNG.Earth-RU)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mapgeom  # noqa: E402
import rupassages  # noqa: E402


class Feats:
    def __init__(self, lengths_m, classes, layers, flags, levels=()):
        coords, off = [], [0]
        for k, L in enumerate(lengths_m):
            d = L / (111320.0 * np.cos(np.radians(60.0)))
            coords += [(30.0, 60.0 + k * 0.01), (30.0 + d, 60.0 + k * 0.01)]
            off.append(len(coords))
        n = len(lengths_m)
        self.lonlat = np.asarray(coords, np.float64)
        self.kind = np.full(n, 2, np.uint8)
        self.part_off = np.arange(n + 1)
        self.ring_off = np.arange(n + 1)
        self.coord_off = np.asarray(off)
        self.attrs = {"class": np.array(classes, dtype=object), "osm_layer": np.array(layers, dtype=float)}
        fi, val, st, en = zip(*flags) if flags else ((), (), (), ())
        self.rules = {"flags": mapgeom.RuleTable(np.array(fi, np.int32), np.array(val, dtype="<U21"),
                                                 np.array(st, np.float32), np.array(en, np.float32))}
        if levels:
            li = [i for i, _ in levels]
            self.rules["level"] = mapgeom.RuleTable(np.array(li, np.int32), np.array([v for _, v in levels], float),
                                                    np.zeros(len(li), np.float32), np.ones(len(li), np.float32))

    def __len__(self):
        return len(self.kind)


def tunnels(f):
    fl = f.rules["flags"]
    return sorted({int(fl.feature[k]) for k in range(len(fl)) if str(fl.value[k]) == "is_tunnel"})


class PassageTest(unittest.TestCase):
    def test_passages_made_ground_tunnels_kept(self):
        f = Feats([30, 30, 30, 300, 30, 200],
                  ["service", "footway", "service", "service", "subway", "service"],
                  [np.nan, np.nan, -1, np.nan, np.nan, np.nan],
                  [(0, "is_tunnel", 0, 1), (1, "is_tunnel", 0, 1), (2, "is_tunnel", 0, 1), (3, "is_tunnel", 0, 1),
                   (4, "is_tunnel", 0, 1), (5, "is_tunnel", .4, .5), (5, "is_bridge", 0, .1)])
        rupassages.apply(f)
        # 0, 1: archway passages; 2: a layer; 3: 300 m long; 4: a subway; 5: its 20 m stretch is a passage
        self.assertEqual(tunnels(f), [2, 3, 4])
        fl = f.rules["flags"]
        self.assertIn("is_bridge", fl.value.tolist())          # other flags untouched

    def test_a_level_keeps_it(self):
        f = Feats([30], ["footway"], [np.nan], [(0, "is_tunnel", 0, 1)], levels=[(0, -3.0)])
        rupassages.apply(f)
        self.assertEqual(tunnels(f), [0])

    def test_never_fails(self):
        class Broken:
            rules = {"flags": None}
            attrs = {}

            def __len__(self):
                return 1
        b = Broken()
        self.assertIs(rupassages.apply(b), b)


if __name__ == "__main__":
    unittest.main()
