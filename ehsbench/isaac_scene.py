"""Isaac Sim's own 3D scene for vr-leader-bench's spectator view: what the simulator simulates, not a model of it.

``StageExport(env)`` reads the running stage (USD) once per task build: every visible mesh and shape (Cube, Sphere,
Cylinder, Capsule, Cone) under /World, with its colour, placed on the rigid body that carries it (the arms' links, the
task's objects) or on the world if nothing moves it. ``payload()`` is the /follower/scene message
(``vr_leader_bench.vr.stage``); ``poses()`` is each body's world pose now, read from the physics, for
/follower/scene_state every step. The headset therefore draws Isaac's room, table, arms and objects exactly where Isaac
has them: no joint mapping, no second model.

Needs a running Isaac Sim (pxr, Isaac Lab); the USD walk is plain pxr and is unit-tested on a hand-made stage.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = "/World"
SHAPES = ("Mesh", "Cube", "Sphere", "Cylinder", "Capsule", "Cone")
DEFAULT_RGBA = (0.7, 0.7, 0.72, 1.0)
CLUSTER = 0.0005
"""Vertices closer than this (m) are merged before sending: the bench simplifies further for the headset."""
COLOR_INPUTS = ("diffuseColor", "diffuse_color_constant", "base_color", "diffuse_tint", "albedo_add")
OPACITY_INPUTS = ("opacity", "opacity_constant")


# --- geometry ------------------------------------------------------------------------------------------------------


def _fan(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Triangles of polygons given as USD faceVertexCounts / faceVertexIndices (fan triangulation)."""
    counts = np.asarray(counts, np.int64)
    indices = np.asarray(indices, np.int64)
    if len(counts) and (counts == 3).all():
        return indices.reshape(-1, 3)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    triangles = []
    for k in range(1, int(counts.max(initial=0)) - 1):   # polygon (v0 .. vn-1) -> (v0, vk, vk+1), k = 1 .. n-2
        first = starts[counts > k + 1]
        triangles.append(np.stack([indices[first], indices[first + k], indices[first + k + 1]], axis=1))
    return np.concatenate(triangles) if triangles else np.zeros((0, 3), np.int64)


def _axis_matrix(axis: str) -> np.ndarray:
    """Rotation taking +z to the shape's axis."""
    if axis == "X":
        return np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    if axis == "Y":
        return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    return np.eye(3)


def shape_triangles(prim) -> tuple[np.ndarray, np.ndarray] | None:
    """(vertices, faces) of a USD gprim in its own frame, or None."""
    import trimesh

    kind = prim.GetTypeName()
    get = lambda name, default: (prim.GetAttribute(name).Get() if prim.GetAttribute(name).HasAuthoredValue()  # noqa: E731
                                 else default)
    if kind == "Mesh":
        points = prim.GetAttribute("points").Get()
        counts = prim.GetAttribute("faceVertexCounts").Get()
        indices = prim.GetAttribute("faceVertexIndices").Get()
        if not points or not counts or not indices:
            return None
        faces = _fan(np.asarray(counts), np.asarray(indices))
        if get("orientation", "rightHanded") == "leftHanded":
            faces = faces[:, ::-1]
        return np.asarray(points, np.float64), faces
    if kind == "Cube":
        mesh = trimesh.creation.box(extents=[float(get("size", 2.0))] * 3)
    elif kind == "Sphere":
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=float(get("radius", 1.0)))
    elif kind in ("Cylinder", "Capsule", "Cone"):
        radius, height = float(get("radius", 1.0)), float(get("height", 2.0 if kind != "Capsule" else 1.0))
        if kind == "Cylinder":
            mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=32)
        elif kind == "Capsule":
            mesh = trimesh.creation.capsule(height=height, radius=radius, count=[32, 16])
        else:
            mesh = trimesh.creation.cone(radius=radius, height=height, sections=32)
            mesh.apply_translation([0.0, 0.0, -height / 2])
        mesh.vertices = mesh.vertices @ _axis_matrix(str(get("axis", "Z"))).T
    else:
        return None
    return np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)


def cluster(vertices: np.ndarray, faces: np.ndarray, cell: float = CLUSTER) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than ``cell`` and drop the triangles that collapse."""
    if cell <= 0 or not len(vertices):
        return vertices, faces
    _, group = np.unique(np.floor(vertices / cell).astype(np.int64), axis=0, return_inverse=True)
    group = group.reshape(-1)
    centres = np.zeros((group.max() + 1, 3))
    np.add.at(centres, group, vertices)
    centres /= np.bincount(group)[:, None]
    merged = group[faces]
    keep = (merged[:, 0] != merged[:, 1]) & (merged[:, 1] != merged[:, 2]) & (merged[:, 0] != merged[:, 2])
    return centres, merged[keep]


def _rows(matrix) -> np.ndarray:
    """A Gf.Matrix4d as numpy (USD row-vector convention: p_world = [p 1] @ M)."""
    return np.array(matrix, dtype=np.float64).reshape(4, 4)


def split_transform(relative: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A row-vector 4x4 (no shear) as (scale (3,), rotation (3, 3) column-vector, translation)."""
    basis = relative[:3, :3]
    scale = np.linalg.norm(basis, axis=1)
    scale = np.where(scale < 1e-12, 1e-12, scale)
    rotation = (basis / scale[:, None]).T
    if np.linalg.det(rotation) < 0:   # a mirror: fold it into the scale
        scale[0] = -scale[0]
        rotation[:, 0] = -rotation[:, 0]
    return scale, rotation, relative[3, :3].copy()


def quat_wxyz(rotation: np.ndarray) -> list[float]:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(rotation).as_quat()
    return [float(w), float(x), float(y), float(z)]


# --- appearance ----------------------------------------------------------------------------------------------------


def _vec(value) -> list[float] | None:
    try:
        return [float(v) for v in value]
    except TypeError:
        return None


def _input_value(shader, name):
    """An input's value, following connections (to the material's interface, say); None if a texture drives it."""
    put = shader.GetInput(name)
    if not put:
        return None
    for attribute in put.GetValueProducingAttributes():
        value = attribute.Get()
        if value is not None:
            return value
    return None


def _srgb(linear: float) -> float:
    """USD colours are linear; the headset page takes display (sRGB) colours."""
    linear = min(max(float(linear), 0.0), 1.0)
    return 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def prim_rgba(prim) -> tuple[float, float, float, float]:
    """The prim's colour (sRGB): its bound material's diffuse colour, else displayColor, else grey."""
    from pxr import Usd, UsdGeom, UsdShade

    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if material:
        color, opacity = None, 1.0
        for node in Usd.PrimRange(material.GetPrim()):
            shader = UsdShade.Shader(node)
            if not shader:
                continue
            for name in COLOR_INPUTS:
                value = _vec(_input_value(shader, name)) if color is None else None
                if value and len(value) >= 3:
                    color = value[:3]
            for name in OPACITY_INPUTS:
                value = _input_value(shader, name)
                if value is not None:
                    try:
                        opacity = float(value)
                    except TypeError:
                        pass
        if color is not None:
            return (*(_srgb(c) for c in color), max(0.15, min(1.0, opacity)))
    gprim = UsdGeom.Gprim(prim)
    colors = gprim.GetDisplayColorAttr().Get() if gprim else None
    if colors:
        opacity = gprim.GetDisplayOpacityAttr().Get()
        alpha = float(opacity[0]) if opacity else 1.0
        return (*(_srgb(c) for c in colors[0]), alpha)
    return DEFAULT_RGBA


def visible(prim) -> bool:
    from pxr import Usd, UsdGeom

    imageable = UsdGeom.Imageable(prim)
    if imageable.ComputeVisibility(Usd.TimeCode.Default()) == UsdGeom.Tokens.invisible:
        return False
    return imageable.ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


# --- the stage -----------------------------------------------------------------------------------------------------


def _diffuse_texture(prim, count):
    """Find a local UsdPreviewSurface texture with per-vertex UVs, as used for the tape labels."""
    from pxr import UsdGeom, UsdShade

    if not prim.HasAttribute("primvars:st"):
        return None
    uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    if not uv or uv.GetInterpolation() != UsdGeom.Tokens.vertex:
        return None
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:
        return None
    surface = material.ComputeSurfaceSource()[0]
    if not surface or surface.GetIdAttr().Get() != "UsdPreviewSurface":
        return None
    color = surface.GetInput("diffuseColor")
    connection = color.GetConnectedSource() if color else None
    if not connection or connection[1] != "rgb":
        return None
    texture = UsdShade.Shader(connection[0].GetPrim())
    if not texture or texture.GetIdAttr().Get() != "UsdUVTexture":
        return None
    asset = texture.GetInput("file").Get()
    if not asset or not asset.resolvedPath or not Path(asset.resolvedPath).is_file():
        return None
    coords = np.asarray(uv.ComputeFlattened(), dtype=np.float32)
    if coords.shape == (count, 2):
        return asset.resolvedPath, coords
    return None


def collect(stage, bodies: dict[str, str], root: str = ROOT, cell: float = CLUSTER, *, textures=None):
    """Walk the stage: (meshes, geoms) for vr_leader_bench.vr.stage.pack. ``bodies``: prim path -> body name; a
    shape is placed on its nearest ancestor body, else on the world. Identical meshes are sent once."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    body_world = {path: _rows(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))) for path in bodies}
    meshes, geoms, seen = [], [], {}
    start = stage.GetPrimAtPath(root)
    if not start:
        return meshes, geoms
    for prim in Usd.PrimRange(start, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if prim.GetTypeName() not in SHAPES or not visible(prim):
            continue
        shape = shape_triangles(prim)
        if shape is None or not len(shape[1]):
            continue
        owner = prim.GetPath()
        while owner != owner.absoluteRootPath and str(owner) not in bodies:
            owner = owner.GetParentPath()
        body_path = str(owner) if str(owner) in bodies else None
        world = _rows(cache.GetLocalToWorldTransform(prim))
        relative = world @ np.linalg.inv(body_world[body_path]) if body_path else world
        scale, rotation, translation = split_transform(relative)
        vertices, faces = shape
        vertices = vertices * scale
        if np.prod(np.sign(scale)) < 0:
            faces = faces[:, ::-1]
        texture = _diffuse_texture(prim, len(vertices)) if textures is not None else None
        if texture is None:
            vertices, faces = cluster(vertices, faces, cell)
        else:
            # Merging vertices would destroy UV seams. Local paths and UVs
            # stay in the camera process, outside the spectator wire format.
            textures[len(geoms)] = texture
        if not len(faces):
            continue
        vertices = vertices.astype(np.float32)
        faces = faces.astype(np.uint32)
        key = hashlib.sha1(vertices.tobytes() + faces.tobytes()).digest()
        if key not in seen:
            seen[key] = len(meshes)
            meshes.append((vertices, faces))
        geoms.append({"body": bodies[body_path] if body_path else None, "mesh": seen[key],
                      "pos": [float(v) for v in translation], "quat": quat_wxyz(rotation),
                      "rgba": [round(float(c), 4) for c in prim_rgba(prim)]})
    return meshes, geoms


def _first_body(stage, root: str, name: str | None = None) -> str | None:
    """The first rigid body at or under ``root`` (named ``name``, if given)."""
    from pxr import Usd, UsdPhysics

    start = stage.GetPrimAtPath(root)
    if not start:
        return None
    for prim in Usd.PrimRange(start, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (name is None or prim.GetName() == name):
            return str(prim.GetPath())
    return None


class StageExport:
    """The running EHSBenchEnv's stage (env 0) for the spectator view; see the module docstring."""

    def __init__(self, env, label: str | None = None, camera: dict | None = None):
        import isaaclab.sim as sim_utils

        from .arena.env import _np

        self._np = _np
        self.env = env
        scene = env.scene
        stage = sim_utils.get_current_stage()
        self.articulations = []   # (articulation, [(index, name)])
        self.objects = []         # (rigid object, name)
        bodies: dict[str, str] = {}
        for key, art in scene.articulations.items():
            root = sim_utils.find_matching_prim_paths(art.cfg.prim_path)[0]
            links = []
            for index, link in enumerate(art.body_names):
                path = _first_body(stage, root, link)
                if path is not None:
                    bodies[path] = f"{key}/{link}"
                    links.append((index, f"{key}/{link}"))
            self.articulations.append((art, links))
        for key, obj in scene.rigid_objects.items():
            path = _first_body(stage, sim_utils.find_matching_prim_paths(obj.cfg.prim_path)[0])
            if path is not None:
                bodies[path] = key
                self.objects.append((obj, key))
        textures = {}
        self.meshes, self.geoms = collect(stage, bodies, textures=textures)
        self.camera_geoms = [dict(geom, texture=textures[i]) if i in textures else geom
                             for i, geom in enumerate(self.geoms)]
        self.bodies = list(bodies.values())
        self.body_paths = {name: path for path, name in bodies.items()}
        self.label = label or f"{env.spec.id} (Isaac Sim)"
        self.camera = camera
        self._realtime = getattr(env, "realtime", None)
        if self._realtime is not None:
            self._realtime.enable_stage_poses()

    def payload(self) -> bytes:
        from vr_leader_bench.vr import stage

        return stage.pack(self.env.spec.id, self.label, self.bodies, self.meshes, self.geoms, self.camera)

    def poses(self) -> dict[str, list[float]]:
        """Each body's world pose now: [x, y, z, qw, qx, qy, qz] (Isaac Lab gives quaternions x y z w)."""
        if self._realtime is not None:
            rows = self._realtime.stage_poses()
            if rows is not None and all(name in rows for name in self.bodies):
                return {name: _pose(rows[name]) for name in self.bodies}
        out = {}
        for art, links in self.articulations:
            poses = self._np(art.data.body_link_pose_w)[0]
            for index, name in links:
                out[name] = _pose(poses[index])
        for obj, name in self.objects:
            out[name] = _pose(self._np(obj.data.body_link_pose_w).reshape(-1, 7)[0])
        return out

    @property
    def triangles(self) -> int:
        return int(sum(len(self.meshes[geom["mesh"]][1]) for geom in self.geoms))


def _pose(row) -> list[float]:
    x, y, z, qx, qy, qz, qw = (float(v) for v in row[:7])
    return [round(x, 5), round(y, 5), round(z, 5), round(qw, 6), round(qx, 6), round(qy, 6), round(qz, 6)]


def spectator_camera(env) -> dict:
    """Start inside the lab, clear of the window and camera stands, facing the grippers."""
    origin = np.asarray(env.origin, float)
    return {"pos": [float(v) for v in origin + (0.61, -0.30, 0.65)],
            "target": [float(v) for v in origin + (0.21, -0.035, 0.124)]}


__all__ = ["StageExport", "collect", "shape_triangles", "spectator_camera", "cluster", "split_transform"]
