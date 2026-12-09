"""Explicit house selection, shared section ownership, baking and collision fallback."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import buildings
import geodesy
import ruhouses
import roads
import threedmr


class Features(SimpleNamespace):
    def __len__(self):
        return len(self.kind)


def features(record, floors=5, cls="apartments"):
    return Features(kind=np.array([3]), attrs={"src_record": np.array([record], object),
                    "num_floors": np.array([floors], object), "class": np.array([cls], object)})


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.frame = geodesy.EnuFrame(59.8409, 30.3444)
        self.box = (-500.0, -500.0, 500.0, 500.0)
        self.row = ruhouses.catalogue()["by_osm"]["w30698249"]

    def entries(self, record="w30698249@21", floors=5, cls="apartments", box=None):
        return ruhouses.custom_entries(self.frame, box or self.box, [features(record, floors, cls)])

    def test_only_whitelisted_five_storey_residential_buildings(self):
        self.assertEqual(len(self.entries()), 1)
        for record, floors, cls in (("w999999@1", 5, "apartments"), ("w30698249@1", 9, "apartments"),
                                   ("w30698249@1", 5, "school"), ("w209338932@1", 9, "apartments")):
            with self.subTest(record=record, floors=floors, cls=cls):
                self.assertEqual(self.entries(record, floors, cls), [])

    def test_source_versions_do_not_change_selection_and_cells_are_deduplicated(self):
        layers = [features("w30698249@1"), features("w30698249@99")]
        self.assertEqual(len(ruhouses.custom_entries(self.frame, self.box, layers)), 1)

    def test_foreign_tiles_and_disabled_feature_keep_the_old_keys(self):
        other = geodesy.EnuFrame(55.75, 37.62)
        self.assertEqual(ruhouses.cache_key(other, self.box), ())
        with mock.patch.object(ruhouses, "ON", False):
            self.assertEqual(self.entries(), [])
            self.assertEqual(ruhouses.cache_key(self.frame, self.box), ())

    def test_missing_asset_leaves_procedural_buildings(self):
        with mock.patch.object(ruhouses, "asset_path", return_value=Path("missing-pilot.glb")):
            self.assertEqual(self.entries(), [])

    def test_every_section_belongs_to_one_tile_and_the_mesh_has_no_length_gap(self):
        whole = self.entries()[0]
        slices = []
        for x0 in range(-512, 512, 64):
            for y0 in range(-512, 512, 64):
                slices.extend(self.entries(box=(x0, y0, x0 + 64, y0 + 64)))
        indices = [i for c in slices for i in c["indices"]]
        self.assertEqual(sorted(indices), list(range(whole["count"])))
        points = np.concatenate([ruhouses.section_mesh(c)[0] for c in slices if c["indices"]])
        u = np.asarray(whole["axis"])
        along = (points[:, :2] * u).sum(1)
        self.assertAlmostEqual(float(along.max() - along.min()), whole["length"], places=5)
        self.assertTrue(np.isfinite(points).all())

    def test_real_asset_and_baked_shapes_use_shared_textures_and_no_visual_collision(self):
        c = self.entries()[0]
        mesh = ruhouses.section_mesh(c)
        self.assertLess(len(mesh[2]), 6398 * c["count"])
        self.assertGreater(len(mesh[2]), 6000 * c["count"])
        self.assertAlmostEqual(float(mesh[0][:, 2].max()), 15.0)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "user" / "temp" / "beamngEarth" / "session"
            out.mkdir(parents=True)
            user = out.parents[2]
            (user / Path(*threedmr.MOD_MATERIALS_REL[:3])).mkdir(parents=True)
            vfs = "/temp/beamngEarth/session"
            ground = lambda la, lo: np.full(np.shape(la), 8.0)
            entries, radii, _ = buildings.custom_models(self.frame, [c], ground, str(out), vfs)
            self.assertTrue(entries)
            self.assertEqual(len(radii), 1)
            self.assertTrue(all(e["col"] is False for e in entries))
            self.assertTrue(all(abs(e["pos"][2] - 7.8) < 1e-9 for e in entries))
            for e in entries:
                self.assertTrue((out / Path(e["shape"]).name).is_file())
            textures = list((out.parent / "threedmr_cache").glob("ru_house_*.png"))
            self.assertEqual(len(textures), 1, "all sections and materials share the atlas")
            material_file = user / Path(*threedmr.MOD_MATERIALS_REL) / threedmr.MATERIALS_FILE
            materials = json.loads(material_file.read_text(encoding="utf-8"))
            self.assertEqual(len(materials), 2)
            self.assertTrue(textures[0].stat().st_size > 0)

    def test_only_successfully_baked_target_visuals_are_replaced_and_collision_stays_small(self):
        c = self.entries()[0]
        ll = np.asarray(self.row["ring"])
        x, y, _ = self.frame.geodetic_to_enu(ll[:, 1], ll[:, 0], np.zeros(len(ll)))
        ring = buildings.clean_ring(np.c_[x, y])
        spec = buildings.plan(ring, {"class": "apartments", "height": 15, "num_floors": 5})
        neighbour = buildings._spec_copy(spec, ring=spec.ring + [40.0, 0.0])
        items = [(spec, 8.0, 8.0), (neighbour, 8.0, 8.0)]
        kept, collision, _ = ruhouses.split_items(items, [c], [], 0, 0)
        self.assertEqual(len(kept), 2)
        self.assertEqual(collision, [])
        c["ground_z"] = 7.8
        radii = [(c["id"], *c["xy"], 0.0)]
        kept, collision, ordinary = ruhouses.split_items(items, [c], radii, 0, 0)
        self.assertEqual(len(kept), 1)
        self.assertIs(kept[0][0], neighbour)
        self.assertEqual(len(collision), 1)
        self.assertEqual(ordinary, [])
        self.assertEqual(collision[0][0].roof, "flat")
        collider = buildings.collision_mesh(collision)
        self.assertLess(len(collider[2]), 100)

    def test_custom_only_tile_keeps_its_wall_collider_and_hides_the_far_proxy(self):
        c = self.entries()[0]
        c["ground_z"] = 7.8
        ll = np.asarray(self.row["ring"])
        x, y, _ = self.frame.geodetic_to_enu(ll[:, 1], ll[:, 0], np.zeros(len(ll)))
        spec = buildings.plan(buildings.clean_ring(np.c_[x, y]),
                              {"class": "apartments", "height": 15, "num_floors": 5})
        entries = [{"shape": "/temp/pilot.cdae", "pos": [*c["xy"], 7.8], "col": False}]
        bld, placed = buildings.road_tile(self.frame, 0, 0, None, None,
                    items=[(spec, 8.0, 8.0)], custom=[c], entries=entries,
                    radii=[(c["id"], *c["xy"], 0.0)])
        self.assertEqual(bld[0], [])
        self.assertIsNotNone(bld[2])
        self.assertEqual(placed, entries)
        with tempfile.TemporaryDirectory() as d:
            path, _ = roads.write_tile(d, "/temp", 1, 0, 0, [], bld=bld, custom_entries=entries)
            payload = json.loads((Path(d) / Path(path).name).read_text())
            self.assertTrue(payload["bldNone"])
            self.assertIn("bldcol", payload)
            self.assertFalse(payload["b3dmr"][0]["col"])

    def test_internal_roof_parapets_are_removed(self):
        c = self.entries()[0]
        points, _, triangles, _, _, _ = ruhouses.section_mesh(c)
        along = (points[:, :2] * np.asarray(c["axis"])).sum(1)
        for i in range(c["count"] - 1):
            joint = (i + 1) * c["length"] / c["count"] - c["length"] / 2
            at_joint = np.abs(along[triangles] - joint).max(1) < 1e-4
            high = points[triangles, 2].max(1) > 14.7
            self.assertFalse(np.any(at_joint & high), "no transverse parapet inside the house")


if __name__ == "__main__":
    unittest.main()
