"""USD assets for the robot and the pickup task's rack, built from task.json and the robot's MJCF.

Runs inside Isaac Sim (pxr, and the MJCF importer for the robot). Everything is written once into a cache directory
and rebuilt only when its sources change:

  * the rack: a static collider made of the task's box primitives, with its visual mesh
  * the tube: one rigid body, body and cap welded (MuJoCo's SDF thread has no Isaac equivalent), with the summed mass
  * the robot: the MJCF converted with Isaac Lab's MjcfConverter, fixed base

task.json gives quaternions as w x y z and MuJoCo sizes (box half-extents; cylinder radius and half-length).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..paths import ASSETS, CACHE as _CACHE

CACHE = _CACHE / "arena_usd"
BUILDER_VERSION = "1"


def _digest(*parts: bytes | str) -> str:
    digest = hashlib.sha256(BUILDER_VERSION.encode())
    for part in parts:
        digest.update(part if isinstance(part, bytes) else part.encode())
    return digest.hexdigest()[:12]


def robot_usd(mjcf: Path, cache: Path = CACHE, *, pads: bool = False) -> Path:
    """Cache the import and the B601-RS constraint layer separately."""
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
    from pxr import Usd

    from . import b601rs

    sources = sorted(mjcf.parent.iterdir())
    key = _digest(*(path.name + str(path.stat().st_size) + str(path.stat().st_mtime_ns) for path in sources if path.is_file()))
    output = cache / f"{mjcf.stem}_{key}"
    usd = output / mjcf.stem / f"{mjcf.stem}.usda"
    if not usd.exists():
        cfg = MjcfConverterCfg(asset_path=str(mjcf), usd_dir=str(output), fix_base=True, force_usd_conversion=True,
                               make_instanceable=False)
        usd = Path(MjcfConverter(cfg).usd_path)
    parts = [Path(b601rs.__file__).read_bytes()]
    if pads:
        from . import tight_cap
        parts.append(Path(tight_cap.__file__).read_bytes())
    configured = usd.with_name(f"{mjcf.stem}_{_digest(*parts)}.usda")
    if not configured.exists():
        stage = Usd.Stage.Open(str(usd))
        if pads:
            tight_cap.add_pads(stage)
        b601rs.configure(stage)
        # The relative payloads stay valid next to the untouched converter output.
        stage.GetRootLayer().Export(str(configured))
    return configured


def task_usds(task: str, cache: Path = CACHE) -> dict[str, Path]:
    """USD files for the task's rack and tube, by name, building them on first use."""
    directory = ASSETS / "tasks" / task
    spec_text = (directory / "task.json").read_text()
    spec = json.loads(spec_text)
    output = cache / f"{task}_{_digest(spec_text)}"
    paths = {"rack": output / "rack.usda", "tube": output / "tube.usda"}
    if all(path.exists() for path in paths.values()):
        return paths
    output.mkdir(parents=True, exist_ok=True)
    rack = spec["rack"]
    _write_body(paths["rack"], "rack", [(rack, np.eye(4))], directory, mass=None)
    tube = spec["tube"]
    T_body_cap = _transform(tube["cap_in_body_frame"]["pos"], tube["cap_in_body_frame"]["quat_wxyz"])
    _write_body(paths["tube"], "tube", [(tube["body"], np.eye(4)), (tube["cap"], T_body_cap)], directory,
                mass=tube["body"]["mass"] + tube["cap"]["mass"])
    return paths


def _transform(t_xyz, q_wxyz) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()
    T[:3, 3] = t_xyz
    return T


def _set_pose(xformable, T: np.ndarray, scale: float | None = None) -> None:
    from pxr import Gf
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*map(float, T[:3, 3])))
    xformable.AddOrientOp().Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
    if scale is not None:
        xformable.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))


def _write_body(path: Path, name: str, parts: list[tuple[dict, np.ndarray]], directory: Path, mass: float | None) -> None:
    """One USD whose default prim is a rigid body (``mass`` given) or a static collider (``mass`` None).

    Each part is a task.json body entry and its pose in the root frame: its collision primitives, friction and visual mesh.
    """
    import trimesh
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    if mass is not None:
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(float(mass))

    for index, (part, T_root_part) in enumerate(parts):
        part_path = f"/{name}/part{index}"
        part_xform = UsdGeom.Xform.Define(stage, part_path)
        _set_pose(part_xform, T_root_part)

        friction = part["collision"][0].get("friction", [1.0])[0]
        material = UsdShade.Material.Define(stage, f"{part_path}/physics_material")
        material_api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        material_api.CreateStaticFrictionAttr(float(friction))
        material_api.CreateDynamicFrictionAttr(float(friction))
        material_api.CreateRestitutionAttr(0.0)

        for number, geom in enumerate(part["collision"]):
            geom_path = f"{part_path}/collision/{geom['type']}{number}"
            if geom["type"] == "box":
                shape = UsdGeom.Cube.Define(stage, geom_path)
                shape.CreateSizeAttr(2.0)
                _set_pose(shape, _transform(geom["pos"], geom["quat_wxyz"]))
                shape.AddScaleOp().Set(Gf.Vec3f(*map(float, geom["size"])))
            elif geom["type"] == "cylinder":
                shape = UsdGeom.Cylinder.Define(stage, geom_path)
                shape.CreateRadiusAttr(float(geom["size"][0]))
                shape.CreateHeightAttr(2.0 * float(geom["size"][1]))
                shape.CreateAxisAttr(UsdGeom.Tokens.z)
                _set_pose(shape, _transform(geom["pos"], geom["quat_wxyz"]))
            else:
                raise ValueError(f"{name}: collision type {geom['type']!r} is not supported")
            shape.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
                material, UsdShade.Tokens.weakerThanDescendants, "physics")

        visual = part.get("visual_mesh")
        if visual:
            mesh_data = trimesh.load(directory / visual["file"], force="mesh")
            mesh = UsdGeom.Mesh.Define(stage, f"{part_path}/visual")
            _set_pose(mesh, np.eye(4), scale=float(visual.get("scale", 1.0)))
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(mesh_data.vertices, np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh_data.faces)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(mesh_data.faces, np.int32).ravel()))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            r, g, b, a = (list(visual.get("rgba", [0.7, 0.7, 0.7, 1.0])) + [1.0])[:4]
            look = UsdShade.Material.Define(stage, f"{part_path}/look")
            shader = UsdShade.Shader.Define(stage, f"{part_path}/look/shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(r, g, b))
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(a))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
            look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
            mesh.CreateDisplayColorAttr([Gf.Vec3f(r, g, b)])
    stage.GetRootLayer().Save()


def load_task_spec(task: str) -> dict:
    """assets/tasks/<task>/task.json: poses as w x y z quaternions, sizes as MuJoCo's (half-extents)."""
    return json.loads((ASSETS / "tasks" / task / "task.json").read_text())
