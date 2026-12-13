"""setkit.mats: the shared materials. Each call returns the same material every time (made on first use).

Most are procedural in world/object space and work on any mesh. Where a material reads a mesh attribute the
attribute is optional: without it the material takes its middle value.
"""
import bpy

from . import core

_C = {}


def _once(key, make):
    m = _C.get(key)
    try:
        probe = next(iter(m.values())) if isinstance(m, dict) else m
        if probe is not None and probe.name:   # still alive in this file
            return m
    except ReferenceError:
        pass
    _C[key] = make()
    return _C[key]


def aged_stone():
    """Dark weathered ashlar. Optional point colour attribute "h2m": R tone 0..1, G soot, B damp, A arris dirt."""
    return _once("stone", core.src("masonry").mat_stone)


def mortar():
    """Recessed joint mortar, darker with height."""
    return _once("mortar", core.src("masonry").mat_mortar)


def flagstone():
    """Worn floor slabs (attributes h2_uvw, h2_a, h2_b are written by floor.flagstones)."""
    return _once("flag", core.src("floor").stone_material)


def floor_dirt():
    return _once("dirt", core.src("floor").dirt_material)


def straw():
    return _once("straw", core.src("floor").rush_material)


def dark_oak(kind="oak"):
    """Aged dark oak for joinery (timber.* uses it). kind: oak, table (waxed, worn), floor (trodden), bench."""
    J = core.src("joinery")
    args = {"oak": dict(dust_up=0.55, light=0.8), "table": dict(dust_up=0.08, table=True, light=0.95),
            "floor": dict(dust_up=0.35, floor=True, light=1.0), "bench": dict(dust_up=0.12, floor=True, light=0.9)}[kind]
    return _once("oak_" + kind, lambda: J.oak("MAT_sk_oak_" + kind, **args))


def hewn_oak():
    """Smoke-darkened hewn structural oak (timber.beam uses it; needs the UV map that beam writes)."""
    return _once("hewn", lambda: core.src("roof").oak_material("MAT_sk_hewn_oak"))


def plank_oak():
    """Weathered door planks (grain runs up z in world space)."""
    return _once("plank", lambda: core.src("masonry").mat_oak("MAT_sk_plank_oak", (38.0, 38.0, 1.4)))


def _metal():
    def make():
        MW = core.src("metalwork")
        MW.MP, MW.PRE = "MAT_sk_metal_", "SK_"
        return MW.make_materials()
    return _once("metal", make)


def wrought_iron():
    """Black forged iron with rust in the hollows. Works on any mesh."""
    return _metal()["iron"]


def pewter():
    """Tarnished pewter. Works on any mesh."""
    return _metal()["pewter"]


def steel():
    """Dull blade steel with rust freckles (instruments, knives)."""
    return _metal()["steel"]


def tallow():
    """Candle wax; glows near a flame where the mesh has a float point attribute "glow"."""
    return _metal()["wax"]


def metal_set():
    """The whole metalwork material dictionary (iron, pewter, steel, wax, molten, wick, flame, veil, tflame, tveil, core, ...)."""
    return _metal()


def old_glass(tint=(0.62, 0.78, 0.66), rough=0.06, name=None):
    """Thick greenish blown glass for jars, flasks and lamp chimneys (solid or thin-walled meshes)."""
    key = name or "MAT_sk_old_glass"

    def make():
        m = bpy.data.materials.new(key)
        m.use_nodes = True
        nt = m.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*tint, 1)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["IOR"].default_value = 1.5
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = 35.0
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.08
        bump.inputs["Distance"].default_value = 0.002
        nt.links.new(n.outputs[0], bump.inputs["Height"])
        nt.links.new(bump.outputs[0], b.inputs["Normal"])
        out = nt.nodes["Material Output"]                     # shadow rays pass (tinted), so a flame inside a chimney lights the room
        tr = nt.nodes.new("ShaderNodeBsdfTransparent")
        tr.inputs["Color"].default_value = (0.75 + 0.25 * tint[0], 0.75 + 0.25 * tint[1], 0.75 + 0.25 * tint[2], 1)
        lp = nt.nodes.new("ShaderNodeLightPath")
        mx = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(lp.outputs["Is Shadow Ray"], mx.inputs[0])
        nt.links.new(b.outputs[0], mx.inputs[1])
        nt.links.new(tr.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
        return m
    return _once(key, make)


def leaded():
    """{"glass": ..., "lead": ..., "iron": ..., "stone": ..., "tracery": ..., "web": ...}: the window materials (glass.* uses them)."""
    return _once("window", core.src("windows")._materials)


def plain(name, colour, rough=0.7, metal=0.0, emit=0.0):
    """A simple one-colour material for small things (name it MAT_<room>2_<part>_<what>)."""
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*colour, 1)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        if emit:
            b.inputs["Emission Color"].default_value = (*colour, 1)
            b.inputs["Emission Strength"].default_value = emit
    return m
