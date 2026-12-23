"""Write the bottle and cap as USD rigid bodies for Isaac Sim / Isaac Lab (PhysX), with SDF thread colliders.

Run with Isaac Sim's Python, after `python tools/build_b601_bottle.py` has written the meshes:

    <isaac python> tools/build_bottle_usd.py

Writes assets/tasks/b601_bottle/usd/bottle.usda and cap.usda (metres, z up), each a rigid body at its
defaultPrim:

  bottle: origin at the bottom centre. Colliders: the body up to the shoulder as a convex hull, and the
          threaded neck as an SDF mesh. Visuals: amber glass and the textured label.
  cap:    origin at the top centre. Collider: the threaded shell as an SDF mesh. Visual: the ribbed cap.

Friction: the cap's material is grippy (1.0). The neck's is 0.25 with the "min" combine mode, so the thread
contacts are 0.25 (plastic on glass) while the fingers still meet 1.0 on the cap.

pxr comes with Isaac Sim, so this only needs `pxr` importable (it does not start the simulator).
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bottle_threads as threads  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
TASK = REPO / "assets" / "tasks" / "b601_bottle"
MESHES = TASK / "meshes"
OUT = TASK / "usd"

BOTTLE_MASS = 0.20 + 0.25 * 1.08   # glass + 250 ml of formalin, as in build_b601_bottle.py
CAP_MASS = 0.008
SDF_RESOLUTION = 384
THREAD_FRICTION = 0.25
GRIP_FRICTION = 1.0
# Swept 0.15 mm to 5 mm under the PD hand (tools/check_cap_thread_isaac.py): 0.15 mm meets the thread surfaces
# (moving ~0.16 mm per step at 1.5 rad/s) too late; from 0.5 mm up the results did not change.
SDF_CONTACT_OFFSET = 0.001


def read_obj(path: Path):
    vertices, uvs, faces, face_uvs = [], [], [], []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append(tuple(map(float, parts[1:4])))
        elif parts[0] == "vt":
            uvs.append(tuple(map(float, parts[1:3])))
        elif parts[0] == "f":
            idx = [p.split("/") for p in parts[1:]]
            faces.append([int(i[0]) - 1 for i in idx])
            if len(idx[0]) > 1 and idx[0][1]:
                face_uvs.append([int(i[1]) - 1 for i in idx])
    return np.array(vertices), np.array(faces), (np.array(uvs) if uvs else None), (np.array(face_uvs) if face_uvs else None)


def add_mesh(stage, path: str, obj: Path):
    from pxr import Gf, Sdf, UsdGeom, Vt

    v, f, uv, fuv = read_obj(obj)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in v]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(x) for x in f]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for x in f for i in x]))
    mesh.CreateSubdivisionSchemeAttr("none")
    lo, hi = v.min(axis=0), v.max(axis=0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*lo), Gf.Vec3f(*hi)]))
    if uv is not None:
        primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                         UsdGeom.Tokens.faceVarying)
        primvar.Set(Vt.Vec2fArray([Gf.Vec2f(*uv[i]) for x in fuv for i in x]))
    return mesh


def preview_material(stage, path: str, color, opacity=1.0, roughness=0.4, metallic=0.0, texture: Path | None = None):
    from pxr import Sdf, UsdShade

    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    if texture is None:
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(tuple(color))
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


def physx_api(prim, schema: str, namespace: str, **attrs):
    """Apply a PhysX API schema by name and set its attributes. PhysxSchema's Python module only exists inside
    a running Kit app; the applied-schema token and namespaced attributes are the same thing on disk."""
    from pxr import Sdf

    types = {bool: Sdf.ValueTypeNames.Bool, int: Sdf.ValueTypeNames.Int, float: Sdf.ValueTypeNames.Float,
             str: Sdf.ValueTypeNames.Token}
    prim.AddAppliedSchema(schema)
    for name, value in attrs.items():
        prim.CreateAttribute(f"{namespace}:{name}", types[type(value)]).Set(value)


def physics_material(stage, path: str, friction: float, combine: str | None = None):
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(friction)
    api.CreateDynamicFrictionAttr(friction)
    api.CreateRestitutionAttr(0.0)
    if combine:
        physx_api(material.GetPrim(), "PhysxMaterialAPI", "physxMaterial", frictionCombineMode=combine)
    return material


def bind(prim, material, purpose=None):
    from pxr import UsdShade

    api = UsdShade.MaterialBindingAPI.Apply(prim)
    if purpose:
        api.Bind(material, UsdShade.Tokens.weakerThanDescendants, purpose)
    else:
        api.Bind(material)


def collider(prim, approximation: str, contact_offset=0.002, rest_offset=0.0):
    from pxr import UsdGeom, UsdPhysics

    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    physx_api(prim, "PhysxCollisionAPI", "physxCollision", contactOffset=float(contact_offset),
              restOffset=float(rest_offset))
    if approximation == "convexHull":   # keep the authored hull: the default limit (64) re-simplifies it
        physx_api(prim, "PhysxConvexHullCollisionAPI", "physxConvexHullCollision", hullVertexLimit=255)
    if approximation == "sdf":
        physx_api(prim, "PhysxSDFMeshCollisionAPI", "physxSDFMeshCollision", sdfResolution=SDF_RESOLUTION,
                  sdfMargin=0.01, sdfNarrowBandThickness=0.01)
    UsdGeom.Imageable(prim).CreatePurposeAttr("guide")  # colliders are not rendered


def rigid_body(prim, mass, com, inertia):
    from pxr import Gf, UsdPhysics

    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(mass)
    m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    physx_api(prim, "PhysxRigidBodyAPI", "physxRigidBody",
              solverPositionIterationCount=192,   # as Isaac Lab's Factory nut threading
              solverVelocityIterationCount=1, maxDepenetrationVelocity=5.0, enableGyroscopicForces=True,
              sleepThreshold=0.0)   # never sleeps: a resting cap must still feel the fingers


def new_stage(path: Path, root: str):
    from pxr import Usd, UsdGeom, UsdPhysics

    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    stage.SetDefaultPrim(prim)
    return stage, prim


LABELS = ("formalin", "water")   # tools/build_b601_bottle.py LABELS


def write_bottle(path: Path, label: str):
    """A bottle with one label. The Arena task spawns one bottle per label and parks the unused one off camera:
    toggling label visibility at reset did not reach the renderer reliably."""
    stage, root = new_stage(path, "/bottle")
    r, h = 0.034, 0.11
    rigid_body(root, BOTTLE_MASS, (0, 0, 0.055),
               (BOTTLE_MASS * (3 * r * r + h * h) / 12,) * 2 + (BOTTLE_MASS * r * r / 2,))
    glass = preview_material(stage, "/bottle/Looks/amber_glass", (0.52, 0.22, 0.03), opacity=0.88, roughness=0.08)
    bind(add_mesh(stage, "/bottle/visuals/glass", MESHES / "bottle_glass.obj").GetPrim(), glass)
    material = preview_material(stage, f"/bottle/Looks/label_{label}", (1, 1, 1), roughness=0.6,
                                texture=Path(f"../meshes/label_{label}.png"))
    bind(add_mesh(stage, f"/bottle/visuals/label_{label}", MESHES / "bottle_label.obj").GetPrim(), material)
    body = add_mesh(stage, "/bottle/collisions/body", MESHES / "bottle_body_collision.obj").GetPrim()
    collider(body, "convexHull")
    glass_friction = physics_material(stage, "/bottle/PhysicsMaterials/glass", 0.6)
    bind(body, glass_friction, "physics")
    shoulder = add_mesh(stage, "/bottle/collisions/shoulder", MESHES / "bottle_shoulder_collision.obj").GetPrim()
    collider(shoulder, "convexHull")
    bind(shoulder, glass_friction, "physics")
    neck = add_mesh(stage, "/bottle/collisions/neck", MESHES / "neck_thread_collision.obj").GetPrim()
    collider(neck, "sdf", contact_offset=SDF_CONTACT_OFFSET)
    thread = physics_material(stage, "/bottle/PhysicsMaterials/thread", THREAD_FRICTION, combine="min")
    bind(neck, thread, "physics")
    lip = add_mesh(stage, "/bottle/collisions/lip_stop", MESHES / "lip_stop_collision.obj").GetPrim()
    collider(lip, "convexHull", contact_offset=SDF_CONTACT_OFFSET)
    bind(lip, thread, "physics")
    stage.GetRootLayer().Save()


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    write_bottle(OUT / "bottle.usda", "formalin")   # the standalone checks' bottle
    for label in LABELS:
        write_bottle(OUT / f"bottle_{label}.usda", label)

    stage, root = new_stage(OUT / "cap.usda", "/cap")
    rigid_body(root, CAP_MASS, (0, 0, -threads.CAP_H / 2), (1.2e-6, 1.2e-6, 1.0e-6))
    black = preview_material(stage, "/cap/Looks/cap_black", (0.03, 0.03, 0.03), roughness=0.5)
    bind(add_mesh(stage, "/cap/visuals/cap", MESHES / "bottle_cap.obj").GetPrim(), black)
    shell = add_mesh(stage, "/cap/collisions/shell", MESHES / "cap_thread_collision.obj").GetPrim()
    collider(shell, "sdf", contact_offset=SDF_CONTACT_OFFSET)
    grip = physics_material(stage, "/cap/PhysicsMaterials/grip", GRIP_FRICTION)
    bind(shell, grip, "physics")
    ceiling = add_mesh(stage, "/cap/collisions/ceiling_stop", MESHES / "ceiling_stop_collision.obj").GetPrim()
    collider(ceiling, "convexHull", contact_offset=SDF_CONTACT_OFFSET)
    bind(ceiling, grip, "physics")
    stage.GetRootLayer().Save()
    print(f"wrote {OUT.relative_to(REPO)}/bottle.usda, bottle_<label>.usda and cap.usda")


def build_scenery():
    """scenery.usda: the arm's bench (a static collider) and task.json's scenery primitives (visual only).

    Origin at the world origin of task.json, z up; a static asset (no rigid body).
    """
    import json
    import re

    from pxr import Gf, UsdGeom, UsdPhysics, Vt

    spec = json.loads((TASK / "task.json").read_text())
    stage, root = new_stage(OUT / "scenery.usda", "/scenery")
    table = spec["table"]
    bench = UsdGeom.Cube.Define(stage, "/scenery/bench_top")
    bench.CreateSizeAttr(2.0)
    xf = UsdGeom.Xformable(bench)
    xf.AddTranslateOp().Set(Gf.Vec3d(*table["center"]))
    xf.AddScaleOp().Set(Gf.Vec3f(*table["half_extents"]))
    bench.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.82, 0.83, 0.80)]))
    UsdPhysics.CollisionAPI.Apply(bench.GetPrim())
    bind(bench.GetPrim(), physics_material(stage, "/scenery/PhysicsMaterials/bench", table["friction"]), "physics")
    UsdGeom.Xform.Define(stage, "/scenery/props")
    for index, item in enumerate(spec["scenery"]):
        if item["name"] == "bench_top":
            continue
        name = re.sub(r"[^A-Za-z0-9_]", "_", item["name"]) or f"geom_{index}"   # USD prim names
        path, kind, size = f"/scenery/props/{name}", item["type"], item["size"]
        if kind == "box":
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(2.0)
            scale = size
        elif kind in ("sphere", "ellipsoid"):
            geom = UsdGeom.Sphere.Define(stage, path)
            geom.CreateRadiusAttr(1.0)
            scale = size if kind == "ellipsoid" else [size[0]] * 3
        elif kind in ("cylinder", "capsule"):
            geom = (UsdGeom.Cylinder if kind == "cylinder" else UsdGeom.Capsule).Define(stage, path)
            geom.CreateRadiusAttr(size[0])
            geom.CreateHeightAttr(2 * size[1])
            geom.CreateAxisAttr("Z")
            scale = None
        else:
            continue
        xf = UsdGeom.Xformable(geom)
        xf.AddTranslateOp().Set(Gf.Vec3d(*item["pos"]))
        w, x, y, z = item["quat_wxyz"]
        xf.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
        if scale is not None:
            xf.AddScaleOp().Set(Gf.Vec3f(*scale))
        r, g, b, a = item["rgba"]
        geom.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(r, g, b)]))
        if a < 1:
            geom.CreateDisplayOpacityAttr(Vt.FloatArray([a]))
    stage.GetRootLayer().Save()
    print(f"wrote {OUT.relative_to(REPO)}/scenery.usda")


if __name__ == "__main__":
    build()
    build_scenery()
