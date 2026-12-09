# Your own 3D objects (local models)

Besides the models of the open library [3dmr.eu](https://3dmr.eu), the server places your own models wherever
you want them: a mast, a monument, a building of your town nobody has uploaded yet. This folder is an example
(`fire_tower_20m.stl`, a 20 m fire lookout tower, and its entry in `local_models.json`).

1. Find the game's user folder (Windows: `%LOCALAPPDATA%\BeamNG\BeamNG.drive\current`, Linux / Proton:
   `~/.local/share/BeamNG/BeamNG.drive/current`) and in it `temp\beamngEarth\threedmr_cache\` (the server
   makes it the first time it looks for models; make it yourself if it is not there yet).
2. Put your model file there: a binary `.stl` (one colour) or a `.glb` (glTF 2.0 binary, with its textures).
   Units are metres; up is +Z for an STL, +Y for a glTF (as exported). The middle of its outline (its
   bounding box seen from above) stands at the given position, its floor on the ground. It is not
   turned: face it the way you want in your modelling tool (+X east, +Y north for an STL).
3. Add an entry for it to `local_models.json` in the same folder (a JSON list, one entry per model):

   ```json
   [
     {
       "file": "fire_tower_20m.stl",
       "lat": 50.24378,
       "lon": 137.93470,
       "factor": [0.784, 0.063, 0.18],
       "title": "Fire lookout tower, 20 m"
     }
   ]
   ```

   - `file`: the model's file name in that folder;
   - `lat`, `lon`: where it stands (degrees, WGS84: right-click on openstreetmap.org, "Show address");
   - `factor` (optional): its colour as sRGB `[r, g, b]` from 0 to 1 (for an STL, which has none of its own);
   - `title` (optional): a name, for you and the log.
4. Drive there (the tiles already loaded keep what they were built with: drive away and back). Places
   visited before are built again: the server's caches know the catalog and its files.

Procedural buildings whose footprint lies under the model are left out, so they do not poke through it.

## Sharing a model with everyone

Upload it to [3dmr.eu](https://3dmr.eu) (an OpenStreetMap account is the login; choose the licence, CC0 or
CC BY 4.0) and tag the OpenStreetMap object it stands for with `3dmr=<the model's id>`. Every BeamNG.Earth
player then gets it where it stands, downloaded when they first drive near it. 3dmr.eu's guide asks for
metres and the model's front towards the south; the server also turns it to match the OpenStreetMap
building's outline.

## Russian five-storey pilot

The fork also uses `ru_khrushchevka_section.glb` automatically for an explicit
catalogue of 15 buildings in Saint Petersburg. It is a section asset, not an entry
to add to the coordinate-based `local_models.json` example above.

`server/data/ru_houses_pilot.json` lists the OSM ways and their complete outlines:

- Yuriya Gagarina Avenue: 38 buildings 1–4, and 46;
- Ordzhonikidze Street: 31 building 2; 35, 37 and 41 buildings 1–2;
- Lensoveta Street: 56, 58 and 60.

The owner supplied the model and confirmed the neighbourhood. The outlines and
five-floor tags were checked against OpenStreetMap on 2026-11-22 (ODbL; the source
URL, element versions and attribution are in the catalogue). Pulkovo Street 3,
9 building 2 and 11 building 2 are tagged as nine-storey buildings and are excluded.
Schools, kindergartens, towers, curved buildings and every unlisted building keep
their existing models.

The model is 18 m long and 15 m high. Sections repeat along the mapped long axis;
their combined length and the body's width fit the outline. Each section belongs
to one tile, including across tile boundaries. All slices share one texture atlas.
The detailed mesh renders without physics collision; lean building-wall colliders
remain. A failed asset load/bake leaves the procedural building visible.

This is an initial generic appearance, not a measured reconstruction of each
building's series or entrance arrangement. Face direction follows a consistent
axis; individual entrance-side overrides can be added after checking in game.

Enabled by default with the asset present; `BNE_RU_HOUSES=0` disables it. Restart
the world server after updating. Asset and catalogue changes are part of the
affected road tiles' cache keys; manual cache deletion is unnecessary. Source ZIPs
include the GLB; packaged apps carry it under `data/ru_houses/`.
