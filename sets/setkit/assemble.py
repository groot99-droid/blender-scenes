"""setkit.assemble: the part of a set assembler that is the same for every room (used by millers_court2.py, leman_street2.py).

run(...) starts a clean file, builds the room and the builder parts, turns every LIGHTS entry into a point light driven by
a control, adds night outside, thin haze, cameras and render defaults, and saves <blend> in the sets folder.
"""
import importlib
import sys
import time

import bpy

from . import core


def run(prefix, folder, blend, spec, build_room, parts, controls, night=((0.02, 0.035, 0.07), 0.6), haze=0.006, close=None, first=None, exposure=0.0, props=None, glow=None):
    """controls: {control name: (light name starts..)}; the first control also takes every light no other claims.
    props(spec): an optional function that places kept prop models. glow: setkit.glow.bloom settings (strength, size, threshold) or None."""
    import kit
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    wanted = argv[0].split(",") if argv else [p for p in parts if (core.SETS / folder / f"{p}.py").exists()]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "AgX", "AgX - Medium High Contrast", exposure
    ctl = bpy.data.objects.new(prefix + "_CONTROLS", None)
    ctl.location = (0, 0, -1)
    sc.collection.objects.link(ctl)
    for c in (*controls, "haze"):
        ctl[c] = 1.0
        ctl.id_properties_ui(c).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0)

    def drive(id_data, path, control, value):
        dr = id_data.driver_add(path).driver
        dr.type = "SCRIPTED"
        v = dr.variables.new()
        v.name, v.targets[0].id, v.targets[0].data_path = "c", ctl, f'["{control}"]'
        dr.expression = f"c * {value}"

    c_light, c_cam = (kit.collection(f"{prefix}_{n}") for n in ("Lights", "Cameras"))
    total, lights = 0, []
    for part in ["room"] + wanted:
        t0 = time.time()
        col = kit.collection(f"{prefix}_{part}" if part != "room" else prefix + "_Room")
        if part == "room":
            lights += build_room(col, spec)
        else:
            mod = importlib.import_module(part)
            mod.build(col, spec)
            lights += list(getattr(mod, "LIGHTS", []))
        bpy.context.view_layer.update()
        n = core.tri_count(col.all_objects)
        total += n
        print(f"PART {part}: {len(col.all_objects)} objects, {n:,} tris in {time.time() - t0:.0f}s")
    if props:
        props(spec)
    for name, loc, watts, colour, radius in lights:
        dl = bpy.data.lights.new(f"{prefix}_L_{name}", "POINT")
        dl.color, dl.shadow_soft_size = colour, radius
        ob = bpy.data.objects.new(dl.name, dl)
        if "bounce" in name.lower() or "fill" in name.lower():
            ob.visible_glossy = False                          # no lamp stands there: a mirror must not show one
        ob.location = loc
        if not name.endswith("_lamp_seen"):                       # the flame or the glow is modelled; the light itself must not show through a pane
            ob.visible_camera = ob.visible_transmission = False
        c_light.objects.link(ob)
        drive(dl, "energy", next((c for c, starts in controls.items() if name.startswith(starts)), next(iter(controls))), watts)
    world = bpy.data.worlds.new(prefix + "_Night")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value, bg.inputs[1].default_value = (*night[0], 1), night[1]
    sc.world = world
    hm = bpy.data.materials.new(f"MAT_{prefix.lower()}_haze")
    hm.use_nodes = True
    nt = hm.node_tree
    nt.nodes.clear()
    out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value, vol.inputs["Anisotropy"].default_value = (0.85, 0.85, 0.85, 1), 0.5
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    drive(vol.inputs["Density"], "default_value", "haze", haze)
    for k, (x0, y0, x1, y1, h) in spec.ROOMS.items():
        me = bpy.data.meshes.new(f"{prefix}_Haze_{k}")
        a, b, c, d, e = x0 + 0.04, x1 - 0.04, y0 + 0.04, y1 - 0.04, h - 0.05
        me.from_pydata([(a, c, 0.02), (b, c, 0.02), (b, d, 0.02), (a, d, 0.02), (a, c, e), (b, c, e), (b, d, e), (a, d, e)], [],
                       [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        me.materials.append(hm)
        hz = bpy.data.objects.new(me.name, me)
        hz.visible_shadow = False
        c_light.objects.link(hz)
    for name, (loc, look, lens) in {**spec.CAMERAS, **(close or {})}.items():
        kit.camera(f"CAM_{prefix}_{name}", loc, look, lens, c_cam)
    sc.camera = bpy.data.objects[f"CAM_{prefix}_{first or next(iter(spec.CAMERAS))}"]
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.volume_bounces, sc.cycles.max_bounces = 256, True, 1, 8
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    if glow:
        from setkit import glow as lens
        lens.bloom(sc, *glow)
    bpy.ops.wm.save_as_mainfile(filepath=str(core.SETS / blend), compress=True)
    print(f"{prefix} DONE parts {wanted}, {len(bpy.data.objects)} objects, {total:,} tris")
