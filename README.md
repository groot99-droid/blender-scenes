# blender-scenes: by ROSW

Blender 5.2 film sets, mostly built in code: real geometry, film-quality lighting, one self-contained Blender file per set.
A set is added here only when it is finished and accepted.

## Accepted sets (2026-12-13)

| Set | Blender file (in the release) | Built by | Stills |
|---|---|---|---|
| Frankenstein's laboratory | `castle_lab2.blend` | `sets/castle_lab2.py`, `sets/lab2/` | `stills/castle_laboratory` |
| The Ten Bells, 1888 | `ten_bells2.blend` | `sets/ten_bells2.py`, `sets/pub2/` | `stills/ten_bells` |
| Leman Street police station, 1888 | `leman_street2.blend` | `sets/leman_street2.py`, `sets/leman2/` | `stills/leman_street_station` |
| Frankenstein's castle, outside (storm, moon, dawn) | `castle_exterior2.blend` | `sets/castle_exterior2.py`, `sets/exterior2/` | `stills/castle_exterior_*` |
| Sector 4, interrogation room INT-04 | `sector4_refined.blend` | `sector4/sector4_refine.py` on the older set file | `stills/sector4` |
| Great hall of Frankenstein's castle | `castle_hall2.blend` | `sets/castle_hall2.py`, `sets/hall2/` | `stills/great_hall` |
| Cellar and crypt | `castle_cellar2.blend` | `sets/castle_cellar2.py`, `sets/cellar2/` | `stills/castle_cellar` |
| Whitechapel, 1888 (night and dusk) | `whitechapel2_night.blend`, `whitechapel2_dusk.blend` | `sets/whitechapel2.py`, `sets/street2/` | `stills/whitechapel_*` |
| 13 Miller's Court, 1888 | `millers_court2.blend` | `sets/millers_court2.py`, `sets/millers2/` | `stills/millers_court` |

The Blender files are in the release **Accepted sets**, not in git, because of their size. Every texture is packed inside them:
download one and open it in Blender 5.2. Each has its cameras ready, and an empty named `*_CONTROLS` with sliders for the lights in most sets.

## Folders

- `sets/setkit/`: the shared library (stone, timber, metal, glass, fire, cloth, Victorian fittings, streets, castles, landscape). Start with its README.
- `sets/<set>/`: one file per part, a `spec.py` with the measurements, and `BRIEFS.md`.
- `sets/tools/`: still renders (`cat_render.py`), fly-throughs (`dolly.py`), a check for floating objects (`support_check.py`), browser walk-throughs (`bake_walk2.py`).
- `sets/PUNCHLIST.md`: what is known to be weak in each set.

To rebuild a set from code you also need two folders that are not in git: `sets/props/` (sculpted models) and `sets/art/` (pictures and surfaces;
`art.zip` in the release). Then: `blender -b --factory-startup --python sets/castle_lab2.py`.

## Credits and licence

To be confirmed before anything here is published. SCP-049 comes from the SCP Foundation wiki (CC BY-SA 3.0, attribution and share-alike apply).
Several sculpted models were generated with Meshy.
