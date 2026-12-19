"""Export the rigged characters (and the rifle) with their clips as GLB. Reads blender/assets, never saves there.
Run with an isolated BLENDER_USER_RESOURCES: blender --background --python export_characters.py -- <out folder> [names]"""
import bpy, math, os, sys
from mathutils import Quaternion, Vector
A="C:/Users/utopi/Pipelines-Plugin-main/room-3d/blender/assets/"
OUT=sys.argv[sys.argv.index("--")+1]
KEEP={"idle","look_around","point","press_button","stop_hand","sit","hands_on_table","hold_cup","walk","run"}
only=[a for a in sys.argv[sys.argv.index("--")+2:] if a!="--author"]

def bake_fingers(arm):
    """Fingers copy hidden, driven curl bones, which the exporter samples as still; twist joints follow the limbs. Key both into every clip."""
    sc=bpy.context.scene; fs=[b for b in arm.pose.bones if any(c.type in("COPY_ROTATION","DAMPED_TRACK") and not c.mute for c in b.constraints)]
    if not fs: return
    def local(): return [arm.convert_space(pose_bone=b,matrix=b.matrix,from_space="POSE",to_space="LOCAL").to_quaternion() for b in fs]
    got={}
    for a in bpy.data.actions:
        arm.animation_data.action=a; f0,f1=(round(v) for v in a.frame_range); got[a.name]=[]
        for f in range(f0,f1+1):
            sc.frame_set(f); got[a.name].append((f,local()))
    for b in fs:
        b.rotation_mode="QUATERNION"
        for c in b.constraints: c.mute=True
    for a in bpy.data.actions:
        arm.animation_data.action=a
        for f,qs in got[a.name]:
            for b,q in zip(fs,qs): b.rotation_quaternion=q; b.keyframe_insert("rotation_quaternion",frame=f)
    arm.animation_data.action=None
    for b in fs: b.rotation_quaternion=(1,0,0,0)


def doctor(arm):
    """SCP-049's file holds a seated pose driven by IK and no clips. Turn the pose into plain bone turns, then author seated clips
    here and the shared standing ones with make_animations.py's own pose table."""
    pb=arm.pose.bones; bpy.context.view_layer.update()
    body=[b for b in pb if not b.name.startswith(("index","middle","ring","pinky","thumb","lid_","ik_","pole_"))]   # parents come first
    seat={b.name:arm.convert_space(pose_bone=b,matrix=b.matrix,from_space="POSE",to_space="LOCAL") for b in body}
    for b in pb:
        for c in b.constraints: c.mute=True
    rest={k:float(arm[k]) for k in arm.keys() if isinstance(arm[k],(int,float))}
    if not arm.animation_data: arm.animation_data_create()
    names={"Hips":"hips","Spine":"spine","Spine01":"chest","Spine02":"chest","neck":"neck","Head":"head"}
    for S,s in(("Left","L"),("Right","R")):
        names.update({S+k:v+"."+s for k,v in(("Shoulder","clavicle"),("Arm","upper_arm"),("ForeArm","forearm"),("Hand","hand"),("UpLeg","thigh"),("Leg","shin"),("Foot","foot"))})
    src=open(A+"../make_animations.py",encoding="utf8").read().split("# ---- contact sheet")[0]
    src=src.replace('class Bones:','OTHER_NAMES.update(DOC)\n\n\nclass Bones:',1)
    keep=sys.argv; sys.argv=["x","--","scp049"]
    # his fingers and eyelids turn about an axis stored on each bone; the shared reset would wipe it and bend them sideways
    src=src.replace('if not pb.name.startswith("curl."):','if not pb.name.startswith("curl.") and pb.rotation_mode!="AXIS_ANGLE":')
    assert "AXIS_ANGLE" in src
    exec(compile(src,"make_animations","exec"),{"__file__":A+"../make_animations.py","__name__":"clips","DOC":names}); sys.argv=keep
    for a in list(bpy.data.actions):
        if a.name not in{"idle","look_around","point","press_button","stop_hand"}: bpy.data.actions.remove(a)
    def clip(name,turns,props,last):
        act=bpy.data.actions.new(name); act.use_fake_user=True; arm.animation_data.action=act
        for b in body:
            b.rotation_mode="QUATERNION"; b.matrix_basis=seat[b.name]
            for f in(1,last): b.keyframe_insert("rotation_quaternion",frame=f); b.keyframe_insert("location",frame=f)
        for nme,keys in turns.items():
            b=pb[nme]; inv=b.bone.matrix_local.to_3x3().inverted(); q0=seat[nme].to_quaternion()
            for f,ax,d in keys:
                b.rotation_quaternion=Quaternion(inv@Vector(ax),math.radians(d))@q0; b.keyframe_insert("rotation_quaternion",frame=f)
        for p in rest:
            for f,v in props.get(p,[(1,rest[p])]): arm[p]=v; arm.keyframe_insert(f'["{p}"]',frame=f)
        arm.animation_data.action=None
        for p,v in rest.items(): arm[p]=v
    X,Z=(1,0,0),(0,0,1)
    def blinks(*fs): return [(1,0.0)]+[k for f in fs for k in((f-3,0.0),(f,1.0),(f+2,1.0),(f+6,0.0))]
    clip("seated",{"chest":[(1,X,0),(49,X,1.4),(97,X,0)],"head":[(1,X,0),(49,X,-1.2),(97,X,0)]},{"blink":blinks(30,80)},97)
    clip("watching",{"neck":[(1,Z,0),(24,Z,10),(60,Z,10),(96,Z,-10),(126,Z,-10),(150,Z,0)],
                     "head":[(1,Z,0),(28,Z,18),(60,Z,18),(100,Z,-18),(126,Z,-18),(150,Z,0)]},{"blink":blinks(44,112)},150)
    g=lambda r:[(1,r),(20,0.0),(36,0.0),(60,0.9),(76,0.9),(100,r)]
    clip("hands",{"head":[(1,X,0),(30,X,5),(80,X,5),(100,X,0)]},{"fist.L":g(rest["fist.L"]),"fist.R":g(rest["fist.R"]),"blink":blinks(50)},100)
    for b in body: b.matrix_basis=seat[b.name]


for n in (only or "scp049 scientist operative hazmat ripper victor creature constable inspector woman rifle".split()):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(os.environ["RIG_DIR"],n+".blend") if os.environ.get("RIG_DIR") else A+n+("_animated.blend" if n=="scp049" and "--author" not in sys.argv else "_rigged.blend"),load_ui=False)
    sc=bpy.context.scene
    for o in [o for o in bpy.data.objects if o.type in("CAMERA","LIGHT","EMPTY")]: bpy.data.objects.remove(o)
    if "CLOTH_SIM" in bpy.data.collections:
        for o in list(bpy.data.collections["CLOTH_SIM"].objects): bpy.data.objects.remove(o)
    arm=next((o for o in bpy.data.objects if o.type=="ARMATURE"),None)
    for a in list(bpy.data.actions):
        l=a.name.lower()
        if "walking" in l: a.name="walk"
        elif "running" in l: a.name="run"
        if a.name not in KEEP|{"seated","watching","hands"}: bpy.data.actions.remove(a)
    if arm and not(n=="scp049" and "--author" in sys.argv): bake_fingers(arm)
    if n=="scp049" and "--author" in sys.argv:              # writes his clips into a file of their own for rig_more_joints.py
        doctor(arm); bpy.ops.wm.save_as_mainfile(filepath=OUT+"/scp049_clips.blend",compress=True); continue
    if arm and arm.animation_data: arm.animation_data.action=None
    sc.frame_set(1)
    bpy.ops.export_scene.gltf(filepath=f"{OUT}/{n}.glb",export_format="GLB",export_animations=bool(arm),export_animation_mode="ACTIONS",
        export_force_sampling=True,export_frame_range=False,export_yup=True,export_cameras=False,export_lights=False,export_extras=False,export_morph=False)
    print("DONE",n,[a.name for a in bpy.data.actions])
