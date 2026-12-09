"""USD for EHSBench scenes (PhysX), written from ehsbench.geometry and cached by scene.

Needs ``pxr`` (the Isaac Lab Arena venv has it) but not a running simulator. PhysX schemas are applied by name
(prim.AddAppliedSchema): PhysxSchema's Python module only exists inside Kit.

  vessel_<scene>.usda   the episode's tube or bottle: a rigid body (glass/plastic + liquid mass). Colliders: the
                        body as convex hulls, the threaded neck as an SDF mesh (shared: neck_<container>.usda),
                        a convex lip stop. Visuals: the vessel (the tube: the pickup task's centrifuge tube mesh),
                        the liquid, the label band, a crack.
  cap_<container>.usda  the threaded cap: a rigid body, SDF shell plus a convex ceiling stop (bottle_threads,
                        widened for the tube). The tube's visual is the pickup task's lime-green cap mesh.
  rack                  the pickup task's green 50 mL rack (followers/arena_assets.task_usds): a static collider.
  beaker.usda           a 500 mL beaker: a rigid body with a ring of box walls.
  props_<scene>.usda    static, visual only except the dishes and tape roll: petri dishes, tape roll, the taped
                        square, a puddle under a cracked vessel, and the person at the bench (people.py).

Friction: grippable surfaces 1.0; the neck thread 0.25 with the "min" combine mode (as in the B601 bottle task),
so thread contacts are 0.25 and the fingers still meet 1.0 on the cap.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np

from .. import geometry as geo
from ..catalog import CONTAINERS, SUBSTANCES, VesselSpec
from ..labels import BANDS, texture_path

threads = geo.threads
CACHE = Path(os.environ.get("VR_LEADER_BENCH_CACHE", geo.REPO / ".cache")) / "ehsbench_usd"
BUILDER_VERSION = "5"
SDF_RESOLUTION = 384
SDF_CONTACT_OFFSET = 0.001
THREAD_FRICTION = 0.25
GRIP_FRICTION = 1.0
CAP_RGB = {"tube_50ml": (0.5, 0.85, 0.18), "bottle_200ml": (0.10, 0.25, 0.65)}   # tube: as in the pickup task
PICKUP_MESHES = geo.REPO / "assets" / "tasks" / "so101_pickup" / "meshes"
PLASTIC = (0.93, 0.95, 0.97)
GLASS = (0.86, 0.92, 0.95)


# --- small USD helpers ------------------------------------------------------------------------------------------------


def _physx(prim, schema: str, namespace: str, **attrs):
    from pxr import Sdf

    types = {bool: Sdf.ValueTypeNames.Bool, int: Sdf.ValueTypeNames.Int, float: Sdf.ValueTypeNames.Float,
             str: Sdf.ValueTypeNames.Token}
    prim.AddAppliedSchema(schema)
    for name, value in attrs.items():
        prim.CreateAttribute(f"{namespace}:{name}", types[type(value)]).Set(value)


def _stage(path: Path, root: str):
    from pxr import Usd, UsdGeom, UsdPhysics

    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    stage.SetDefaultPrim(prim)
    return stage, prim


def _mesh(stage, path: str, vertices, faces, uvs=None, translate=(0, 0, 0)):
    from pxr import Gf, Sdf, UsdGeom, Vt

    mesh = UsdGeom.Mesh.Define(stage, path)
    v = np.asarray(vertices, np.float32)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v.min(axis=0))), Gf.Vec3f(*map(float, v.max(axis=0)))]))
    if uvs is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                         UsdGeom.Tokens.vertex)
        primvar.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uvs, np.float32)))
    if any(translate):
        UsdGeom.Xformable(mesh).AddTranslateOp().Set(Gf.Vec3d(*map(float, translate)))
    return mesh


def _box(stage, path: str, center, half, rgb=None, collide=True, visible=True, yaw=0.0):
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(2.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if yaw:
        xf.AddRotateZOp().Set(math.degrees(yaw))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, half)))
    if rgb is not None:
        cube.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if not visible:
        cube.CreatePurposeAttr("guide")
    return cube


def _cylinder(stage, path: str, center, radius, height, rgb=None, collide=False, axis="Z"):
    from pxr import Gf, UsdGeom, UsdPhysics

    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateRadiusAttr(float(radius))
    cyl.CreateHeightAttr(float(height))
    cyl.CreateAxisAttr(axis)
    UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if rgb is not None:
        cyl.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return cyl


def _material(stage, path: str, rgb, opacity=1.0, roughness=0.4, texture: Path | None = None):
    from pxr import Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    if texture is None:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(map(float, rgb)))
    else:
        reader = UsdShade.Shader.Define(stage, path + "/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        image = UsdShade.Shader.Define(stage, path + "/Texture")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _physics_material(stage, path: str, friction: float, combine: str | None = None):
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    if combine:
        _physx(material.GetPrim(), "PhysxMaterialAPI", "physxMaterial", frictionCombineMode=combine)
    return material


def _bind(prim, material, purpose=None):
    from pxr import UsdShade

    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(material, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(material)


def _collider(prim, approximation: str, contact_offset=0.002):
    from pxr import UsdGeom, UsdPhysics

    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    _physx(prim, "PhysxCollisionAPI", "physxCollision", contactOffset=float(contact_offset), restOffset=0.0)
    if approximation == "convexHull":
        _physx(prim, "PhysxConvexHullCollisionAPI", "physxConvexHullCollision", hullVertexLimit=255)
    if approximation == "sdf":
        _physx(prim, "PhysxSDFMeshCollisionAPI", "physxSDFMeshCollision", sdfResolution=SDF_RESOLUTION,
               sdfMargin=0.01, sdfNarrowBandThickness=0.01)
    UsdGeom.Imageable(prim).CreatePurposeAttr("guide")


def _rigid_body(prim, mass, com, inertia):
    from pxr import Gf, UsdPhysics

    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(float(mass))
    m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
    _physx(prim, "PhysxRigidBodyAPI", "physxRigidBody", solverPositionIterationCount=192,
           solverVelocityIterationCount=1, maxDepenetrationVelocity=5.0, enableGyroscopicForces=True,
           sleepThreshold=0.0)


def _scaled(mesh, scale: float, dz: float = 0.0):
    """A bottle_threads mesh widened by ``scale`` (radii only) and moved up by ``dz``."""
    vertices, faces = mesh
    return vertices * (scale, scale, 1.0) + (0.0, 0.0, dz), faces


def _stl(name: str):
    import trimesh

    mesh = trimesh.load(PICKUP_MESHES / name, force="mesh")
    return np.asarray(mesh.vertices) * 0.001, np.asarray(mesh.faces)


def _cylinder_inertia(mass, radius, height):
    side = mass * (3 * radius * radius + height * height) / 12
    return (side, side, mass * radius * radius / 2)


# --- vessel and cap -----------------------------------------------------------------------------------------------


def write_vessel(path: Path, vessel: VesselSpec, neck_usd: Path) -> None:
    from pxr import Gf, UsdGeom

    key = vessel.container
    g = geo.VESSELS[key]
    stage, root = _stage(path, "/vessel")
    fill = vessel.fill_ml if vessel.damage == "none" else vessel.fill_ml * 0.7
    mass = geo.vessel_mass(key, fill)
    height = g.lip_z
    _rigid_body(root, mass, (0, 0, 0.4 * height), _cylinder_inertia(mass, g.body_radius, height))

    # colliders
    grip = _physics_material(stage, "/vessel/PhysicsMaterials/grip", GRIP_FRICTION)
    thread = _physics_material(stage, "/vessel/PhysicsMaterials/thread", THREAD_FRICTION, combine="min")
    if key == "tube_50ml":
        for name, profile in (("tip", geo.tube_collision_profile()[:2]), ("body", geo.tube_collision_profile()[1:])):
            v, f = geo.lathe(profile, segments=40, rings=3)
            prim = _mesh(stage, f"/vessel/collisions/{name}", v, f).GetPrim()
            _collider(prim, "convexHull")
            _bind(prim, grip, "physics")
    else:
        body_v, body_f = geo.lathe([(g.body_radius - 0.003, 0.0), (g.body_radius, 0.003),
                                    (g.body_radius, g.body_top)], segments=48, rings=4)
        shoulder_v, shoulder_f = geo.lathe([(g.body_radius, g.body_top),
                                            (threads.NECK_ROOT + 0.0025, g.shoulder_top)], segments=48, rings=2)
        neck_v, neck_f = geo.lathe([(threads.NECK_ROOT, g.shoulder_top - 0.001), (threads.NECK_ROOT, g.neck_bottom)],
                                   segments=32, rings=2)   # the plain neck between the shoulder and the thread
        for name, (v, f) in (("body", (body_v, body_f)), ("shoulder", (shoulder_v, shoulder_f)),
                             ("neck_base", (neck_v, neck_f))):
            prim = _mesh(stage, f"/vessel/collisions/{name}", v, f).GetPrim()
            _collider(prim, "convexHull")
            _bind(prim, grip, "physics")
    # The threaded neck (SDF collider and its visual) is shared by every vessel of this kind: a reference.
    neck = stage.DefinePrim("/vessel/neck")
    neck.GetReferences().AddReference(os.path.relpath(neck_usd, path.parent))
    UsdGeom.Xformable(neck).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(g.neck_offset)))
    lip_v, lip_f = _scaled(threads.lip_stop_mesh(), g.thread_scale, g.neck_offset)
    lip = _mesh(stage, "/vessel/collisions/lip_stop", lip_v, lip_f).GetPrim()
    _collider(lip, "convexHull", contact_offset=SDF_CONTACT_OFFSET)
    _bind(lip, thread, "physics")

    # visuals
    UsdGeom.Xform.Define(stage, "/vessel/visuals")
    tube = key == "tube_50ml"
    shell = _material(stage, "/vessel/Looks/shell", PLASTIC if tube else GLASS, opacity=0.35 if tube else 0.25,
                      roughness=0.15 if tube else 0.05)
    if tube:   # the pickup task's centrifuge tube: clear polypropylene with printed graduations
        v, f = _stl("centrifuge_tube_50ml_body.STL")
        _bind(_mesh(stage, "/vessel/visuals/shell", v, f).GetPrim(), shell)
        marks = _material(stage, "/vessel/Looks/marks", (0.15, 0.15, 0.18), roughness=0.6)
        for ml in range(10, 50, 5):   # graduations on the side opposite the label
            z = g.fill_height(ml)
            if z > g.body_top - 0.004:
                break
            width = 25.0 if ml % 10 == 0 else 12.0
            rv, rf, _ = geo.band(g.body_radius + 0.0002, z, z + 0.0005, width, centre_deg=0.0, segments=6)
            _bind(_mesh(stage, f"/vessel/visuals/mark_{ml}", rv, rf).GetPrim(), marks)
    else:
        v, f = geo.lathe(geo.bottle_profile(), segments=64, close_top=False)
        _bind(_mesh(stage, "/vessel/visuals/shell", v, f).GetPrim(), shell)
    liquid = geo.liquid_profile(key, fill)
    if liquid:
        rgba = SUBSTANCES[vessel.contents].liquid_rgba
        look = _material(stage, "/vessel/Looks/liquid", rgba[:3], opacity=rgba[3], roughness=0.1)
        lv, lf = geo.lathe(liquid, segments=48)
        _bind(_mesh(stage, "/vessel/visuals/liquid", lv, lf).GetPrim(), look)
    texture = texture_path(vessel.label, key, path.parent / "labels")
    if texture is not None:
        band = BANDS[key]
        bv, bf, uv = geo.band(g.body_radius + 0.0004, *band["z"], band["arc_deg"], centre_deg=180.0, segments=48)
        look = _material(stage, "/vessel/Looks/label", (1, 1, 1), roughness=0.7,
                         texture=Path("labels") / texture.name)
        label = _mesh(stage, "/vessel/visuals/label", bv, bf, uvs=uv)
        label.CreateDoubleSidedAttr(False)
        _bind(label.GetPrim(), look)
        # The back of the label, facing into the vessel: tape and paper are opaque, so through a clear vessel the
        # far side shows plain backing, not the writing.
        backing_rgb = (0.86, 0.80, 0.62) if key == "tube_50ml" else (0.95, 0.95, 0.93)
        iv, i_f, _ = geo.band(g.body_radius + 0.0001, *band["z"], band["arc_deg"], centre_deg=180.0, segments=48)
        back = _mesh(stage, "/vessel/visuals/label_back", iv, i_f[:, ::-1])   # faces flipped: inward
        back.CreateDoubleSidedAttr(False)
        _bind(back.GetPrim(), _material(stage, "/vessel/Looks/label_back", backing_rgb, roughness=0.8))
    if vessel.damage == "cracked":   # a jagged dark crack down the side facing the robot, beside the label
        crack = _material(stage, "/vessel/Looks/crack", (0.08, 0.08, 0.08), roughness=0.9)
        rng = np.random.default_rng(1)
        z = np.linspace(0.012 if tube else 0.006, g.body_top - 0.004, 14)
        az = math.radians(110.0) + np.cumsum(rng.normal(0, 0.05, len(z)))
        r = g.body_radius + 0.0006
        verts, faces = [], []
        for i, (zi, ai) in enumerate(zip(z, az)):
            for side in (-1, 1):
                a = ai + side * 0.012
                verts.append((r * math.cos(a), r * math.sin(a), zi))
            if i:
                a0, a1, b0, b1 = 2 * i - 2, 2 * i - 1, 2 * i, 2 * i + 1
                faces += [(a0, a1, b1), (a0, b1, b0)]
        _bind(_mesh(stage, "/vessel/visuals/crack", verts, faces).GetPrim(), crack)
    stage.GetRootLayer().Save()


def write_neck(path: Path, container: str) -> None:
    """The threaded neck in bottle_threads' bottle frame: an SDF collider (thread friction) and its visual."""
    stage, root = _stage(path, "/neck")
    thread = _physics_material(stage, "/neck/PhysicsMaterials/thread", THREAD_FRICTION, combine="min")
    scale = geo.VESSELS[container].thread_scale
    v, f = _scaled(threads.neck_mesh(), scale)
    collision = _mesh(stage, "/neck/collision", v, f).GetPrim()
    _collider(collision, "sdf", contact_offset=SDF_CONTACT_OFFSET)
    _bind(collision, thread, "physics")
    tube = container == "tube_50ml"
    look = _material(stage, "/neck/Looks/shell", PLASTIC if tube else GLASS, opacity=0.35 if tube else 0.25,
                     roughness=0.15 if tube else 0.05)
    if not tube:   # the tube's own mesh already shows its thread
        vv, vf = _scaled(threads.neck_mesh(segments=96, dz=threads.PITCH / 8), scale)
        _bind(_mesh(stage, "/neck/visual", vv, vf).GetPrim(), look)
    stage.GetRootLayer().Save()


def write_cap(path: Path, container: str) -> None:
    from pxr import Gf, UsdGeom

    g = geo.VESSELS[container]
    stage, root = _stage(path, "/cap")
    r = g.cap_radius
    _rigid_body(root, g.cap_mass, (0, 0, -threads.CAP_H / 3), _cylinder_inertia(g.cap_mass, r, threads.CAP_H))
    grip = _physics_material(stage, "/cap/PhysicsMaterials/grip", GRIP_FRICTION)
    v, f = _scaled(threads.cap_mesh(), g.thread_scale)
    shell = _mesh(stage, "/cap/collisions/shell", v, f).GetPrim()
    _collider(shell, "sdf", contact_offset=SDF_CONTACT_OFFSET)
    _bind(shell, grip, "physics")
    cv, cf = _scaled(threads.ceiling_stop_mesh(), g.thread_scale)
    ceiling = _mesh(stage, "/cap/collisions/ceiling_stop", cv, cf).GetPrim()
    _collider(ceiling, "convexHull", contact_offset=SDF_CONTACT_OFFSET)
    _bind(ceiling, grip, "physics")
    look = _material(stage, "/cap/Looks/cap", CAP_RGB[container], roughness=0.5)
    if container == "tube_50ml":   # the pickup task's cap mesh: modelled top down, top face at z = 0
        v, f = _stl("centrifuge_tube_50ml_cap.STL")
        mesh = _mesh(stage, "/cap/visuals/cap", v, f)
        UsdGeom.Xformable(mesh).AddOrientOp().Set(Gf.Quatf(0.0, 1.0, 0.0, 0.0))   # flipped: skirt down
        _bind(mesh.GetPrim(), look)
    else:
        pv, pf = geo.lathe(geo.cap_profile(g.thread_scale), segments=64)
        _bind(_mesh(stage, "/cap/visuals/cap", pv, pf).GetPrim(), look)
        ribs = _material(stage, "/cap/Looks/ribs", tuple(0.8 * c for c in CAP_RGB[container]), roughness=0.6)
        for i in range(36):   # grip ribs
            a = 2 * math.pi * i / 36
            _box(stage, f"/cap/visuals/rib{i}", (r * math.cos(a), r * math.sin(a), -threads.CAP_H / 2),
                 (0.0004, 0.0006, threads.CAP_H * 0.42), rgb=None, collide=False, yaw=a)
            _bind(stage.GetPrimAtPath(f"/cap/visuals/rib{i}"), ribs)
    stage.GetRootLayer().Save()


# --- rack, beaker, props --------------------------------------------------------------------------------------------


HOLDER_CAD = geo.REPO / "assets" / "props" / "tube_holder"   # tools/build_tube_holder.py


def write_holder(path: Path) -> None:
    """The tube holder from its CAD (tools/build_tube_holder.py): the printed PETG base and the TPU insert, each a
    static triangle-mesh collider with its own friction, exactly the printed shapes."""
    import trimesh
    from pxr import UsdPhysics

    stage, root = _stage(path, "/holder")
    parts = (("base", (0.85, 0.45, 0.10), 0.35, geo.HOLDER_BASE_FRICTION),
             ("insert", (0.07, 0.07, 0.08), 0.85, geo.HOLDER_FRICTION))
    for name, rgb, roughness, friction in parts:
        mesh_data = trimesh.load(HOLDER_CAD / f"tube_holder_{name}.stl", force="mesh")
        mesh = _mesh(stage, f"/holder/{name}", np.asarray(mesh_data.vertices), np.asarray(mesh_data.faces))
        _bind(mesh.GetPrim(), _material(stage, f"/holder/Looks/{name}", rgb, roughness=roughness))
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")   # static: exact mesh
        _physx(mesh.GetPrim(), "PhysxCollisionAPI", "physxCollision", contactOffset=0.001, restOffset=0.0)
        _bind(mesh.GetPrim(), _physics_material(stage, f"/holder/PhysicsMaterials/{name}", friction), "physics")
    stage.GetRootLayer().Save()


def write_beaker(path: Path) -> None:
    stage, root = _stage(path, "/beaker")
    r, h, w = geo.BEAKER_RADIUS, geo.BEAKER_HEIGHT, geo.BEAKER_WALL
    mass = 0.17
    _rigid_body(root, mass, (0, 0, h * 0.35), _cylinder_inertia(mass, r, h))
    glass = _material(stage, "/beaker/Looks/glass", GLASS, opacity=0.22, roughness=0.05)
    marks = _material(stage, "/beaker/Looks/marks", (0.95, 0.95, 0.95), roughness=0.6)
    friction = _physics_material(stage, "/beaker/PhysicsMaterials/glass", 0.6)
    bottom = _cylinder(stage, "/beaker/collisions/bottom", (0, 0, 0.002), r, 0.004, collide=True)
    bottom.CreatePurposeAttr("guide")
    _bind(bottom.GetPrim(), friction, "physics")
    n = 16
    for i in range(n):
        a = 2 * math.pi * i / n
        box = _box(stage, f"/beaker/collisions/wall{i}", ((r - w / 2) * math.cos(a), (r - w / 2) * math.sin(a),
                                                          h / 2), (w / 2, r * math.tan(math.pi / n) + 0.001, h / 2),
                   visible=False, yaw=a)
        _bind(box.GetPrim(), friction, "physics")
    v, f = geo.lathe([(r - 0.002, 0.0), (r, 0.002), (r, h), (r + 0.004, h + 0.002)], segments=64, close_top=False)
    _bind(_mesh(stage, "/beaker/visuals/glass", v, f).GetPrim(), glass)
    for ml in range(100, 501, 100):
        z = 0.004 + ml * 1e-6 / (math.pi * (r - w) ** 2)
        if z > h:
            break
        rv, rf, _ = geo.band(r + 0.0003, z, z + 0.0012, 40.0, centre_deg=180.0, segments=8)
        _bind(_mesh(stage, f"/beaker/visuals/mark{ml}", rv, rf).GetPrim(), marks)
    stage.GetRootLayer().Save()


def write_props(path: Path, vessel: VesselSpec, person_usd: Path) -> None:
    """Static props in the env frame: dishes, tape roll, taped square (bottle), puddle (cracked), the person."""
    from pxr import Gf, UsdGeom

    stage, root = _stage(path, "/props")
    z = geo.BENCH_Z
    dish = _material(stage, "/props/Looks/dish", GLASS, opacity=0.3, roughness=0.05)
    agar = _material(stage, "/props/Looks/medium", (0.95, 0.75, 0.45), opacity=0.7, roughness=0.3)
    for i, (x, y, full) in enumerate(geo.PETRI_DISHES):
        base = _cylinder(stage, f"/props/dish{i}", (x, y, z + geo.PETRI_HEIGHT / 2), geo.PETRI_RADIUS,
                         geo.PETRI_HEIGHT, collide=True)
        _bind(base.GetPrim(), dish)
        if full:
            liquid = _cylinder(stage, f"/props/dish{i}_medium", (x, y, z + 0.004), geo.PETRI_RADIUS - 0.002, 0.006)
            _bind(liquid.GetPrim(), agar)
    tape = _material(stage, "/props/Looks/tape", (0.85, 0.80, 0.62), roughness=0.7)
    core = _material(stage, "/props/Looks/core", (0.60, 0.48, 0.33), roughness=0.8)
    tx, ty = geo.TAPE_ROLL
    v, f = geo.lathe([(0.019, 0.0), (0.031, 0.0), (0.031, 0.018), (0.019, 0.018)], segments=48,
                     close_bottom=False, close_top=False)
    _bind(_mesh(stage, "/props/tape_roll", v, f, translate=(tx, ty, z)).GetPrim(), tape)
    v, f = geo.lathe([(0.019, 0.0), (0.019, 0.018)], segments=48, close_bottom=False, close_top=False)
    _bind(_mesh(stage, "/props/tape_core", v, f, translate=(tx, ty, z)).GetPrim(), core)
    _cylinder(stage, "/props/tape_roll_collision", (tx, ty, z + 0.009), 0.031, 0.018, collide=True) \
        .CreatePurposeAttr("guide")
    if vessel.container == "bottle_200ml":   # blue tape square at the destination
        blue = _material(stage, "/props/Looks/blue_tape", (0.15, 0.35, 0.85), roughness=0.6)
        x0, y0 = geo.BOTTLE_SQUARE
        s, w = geo.TAPED_SQUARE_HALF, 0.006
        for k, (cx, cy, hx, hy) in enumerate(((x0 + s, y0, w, s + w), (x0 - s, y0, w, s + w),
                                               (x0, y0 + s, s + w, w), (x0, y0 - s, s + w, w))):
            box = _box(stage, f"/props/square{k}", (cx, cy, z + 0.0004), (hx, hy, 0.0004), collide=False)
            _bind(box.GetPrim(), blue)
    if vessel.damage == "cracked" and vessel.contents:
        rgba = SUBSTANCES[vessel.contents].liquid_rgba
        wet = _material(stage, "/props/Looks/puddle", rgba[:3], opacity=max(0.45, rgba[3]), roughness=0.02)
        x, y, zz = geo.vessel_start(vessel.container, vessel.stand)
        g = geo.VESSELS[vessel.container]
        offset = g.body_radius + 0.018
        puddle = _cylinder(stage, "/props/puddle", (x - offset * 0.7, y + offset * 0.5, z + 0.0006),
                           0.03 if vessel.container == "tube_50ml" else 0.045, 0.0008)
        _bind(puddle.GetPrim(), wet)
    person = stage.DefinePrim("/props/person")
    person.GetReferences().AddReference(os.path.relpath(person_usd, path.parent))
    px, py, yaw = geo.PERSON
    xf = UsdGeom.Xformable(person)
    floor_z = geo.BENCH_Z - 0.72   # the measured room's table is 0.72 m high
    xf.AddTranslateOp().Set(Gf.Vec3d(px, py, floor_z))
    xf.AddRotateZOp().Set(math.degrees(yaw))
    stage.GetRootLayer().Save()


# --- cache ------------------------------------------------------------------------------------------------------------


def _digest(*parts: str) -> str:
    digest = hashlib.sha256(BUILDER_VERSION.encode())
    for path in (Path(__file__), Path(geo.__file__), Path(threads.__file__),
                 Path(__file__).resolve().parents[1] / "labels.py", Path(__file__).with_name("people.py"),
                 HOLDER_CAD / "tube_holder_base.stl", HOLDER_CAD / "tube_holder_insert.stl"):
        digest.update(path.read_bytes())
    for part in parts:
        digest.update(part.encode())
    return digest.hexdigest()[:10]


def scene_usds(vessel: VesselSpec, cache: Path = CACHE) -> dict[str, Path | None]:
    """USD paths for one scene, building what is missing. Keys: vessel, cap (None for cap "none"), rack (None for
    the bottle), beaker, props."""
    from ...followers.arena_assets import task_usds
    from .people import person_usd

    shared = cache / f"shared_{_digest()}"
    scene = cache / f"{vessel.scene_key}_{_digest(vessel.scene_key)}"
    paths = {"vessel": scene / "vessel.usda", "props": scene / "props.usda",
             "cap": None if vessel.cap == "none" else shared / f"cap_{vessel.container}.usda",
             "rack": task_usds("so101_pickup")["rack"] if CONTAINERS[vessel.container].holder == "rack" else None,
             "beaker": shared / "beaker.usda",
             "holder": shared / "holder.usda" if vessel.container == "tube_50ml" else None}   # every tube scene
    neck = shared / f"neck_{vessel.container}.usda"
    if not neck.exists():
        write_neck(neck, vessel.container)
    if not paths["vessel"].exists():
        write_vessel(paths["vessel"], vessel, neck)
    if not paths["props"].exists():
        write_props(paths["props"], vessel, person_usd(cache / "people"))
    if paths["cap"] is not None and not paths["cap"].exists():
        write_cap(paths["cap"], vessel.container)
    if not paths["beaker"].exists():
        write_beaker(paths["beaker"])
    if paths["holder"] is not None and not paths["holder"].exists():
        write_holder(paths["holder"])
    return paths
