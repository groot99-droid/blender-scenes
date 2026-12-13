"""Camera bloom for a set: a compositor Glare node (Bloom) on linear light, before the view transform.

    from setkit import glow
    glow.bloom(scene, strength=1.0, size=0.5, threshold=6.0)

The threshold is in scene-linear units and high on purpose: walls and china stay far below it, so only arcs, flame cores and lamps bloom.
Blender 5.2 API: the scene's compositing_node_group (a CompositorNodeTree), Render Layers -> Glare -> Group Output.  Works headless
with Cycles.  Safe to call twice: the nodes are named LAB_Glow_* and are reused, only their settings change.
"""
import bpy


def _set(node, names, value):
    """Set the first input socket (or, failing that, property) of `node` whose name is in `names`; return the name used or None."""
    for n in names:
        s = node.inputs.get(n)
        if s is not None and hasattr(s, "default_value"):
            s.default_value = value
            return n
    for n in names:
        a = n.lower().replace(" ", "_")
        if hasattr(node, a):
            setattr(node, a, value)
            return a
    return None


def bloom(scene, strength=1.0, size=0.5, threshold=6.0, tint=None):
    tree = scene.compositing_node_group
    if tree is None:
        tree = bpy.data.node_groups.new("LAB_Glow", "CompositorNodeTree")
        scene.compositing_node_group = tree
    scene.render.use_compositing = True
    nodes = tree.nodes
    rl = nodes.get("LAB_Glow_RL")
    gl = nodes.get("LAB_Glow_Glare")
    if rl is None:
        rl = nodes.new("CompositorNodeRLayers")
        rl.name = "LAB_Glow_RL"
    if gl is None:
        gl = nodes.new("CompositorNodeGlare")
        gl.name = "LAB_Glow_Glare"
        gl.location = (300, 0)
    out = next((n for n in nodes if n.bl_idname == "NodeGroupOutput"), None)
    if out is None:
        out = nodes.new("NodeGroupOutput")
        out.location = (600, 0)
    if not any(i.name == "Image" and i.in_out == "OUTPUT" for i in tree.interface.items_tree if hasattr(i, "in_out")):
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    used = {
        "type": _set(gl, ["Type", "Glare Type"], "Bloom"),
        "threshold": _set(gl, ["Threshold"], threshold),
        "strength": _set(gl, ["Strength", "Mix"], strength),
        "size": _set(gl, ["Size"], size),
        "tint": _set(gl, ["Tint"], (*tint, 1.0)) if tint else None,       # colour of the glow only, not of the picture
    }
    for a, b, sa, sb in ((rl, gl, "Image", "Image"), (gl, out, "Image", "Image")):
        if not any(lk.from_node == a and lk.to_node == b for lk in tree.links):
            tree.links.new(a.outputs[sa], b.inputs[sb])
    print("PART STATS glow bloom set up:", used, "inputs", [i.name for i in gl.inputs])
    return gl
