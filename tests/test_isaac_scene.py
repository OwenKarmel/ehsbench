"""ehsbench.isaac_scene's USD walk, on a hand-made stage (pxr only, no Isaac Sim): every exported shape, put back on its
body, lands exactly where USD has it."""

import math
import os
import sys

import numpy as np
import pytest

pxr = pytest.importorskip("pxr")
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

from ehsbench import isaac_scene  # noqa: E402

VRLB = os.environ.get("VRLB")


def make_stage():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.Xform.Define(stage, "/World")
    link = UsdGeom.Xform.Define(stage, "/World/envs/env_0/arm/link1")
    link.AddTranslateOp().Set(Gf.Vec3d(0.4, 0.1, 0.2))
    link.AddRotateZOp().Set(30.0)
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    visuals = UsdGeom.Xform.Define(stage, "/World/envs/env_0/arm/link1/visuals")
    visuals.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.05))
    visuals.AddRotateXOp().Set(90.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/envs/env_0/arm/link1/visuals/shell")
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001, 0.001, 0.001))   # millimetre STL
    mesh.CreatePointsAttr([(0, 0, 0), (40, 0, 0), (40, 30, 0), (0, 30, 0)])
    mesh.CreateFaceVertexCountsAttr([4])                      # a quad: two triangles
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    material = UsdShade.Material.Define(stage, "/World/Looks/lime")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/lime/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    # As the robot's USD has it: the shader's colour connected to the material's interface input.
    colour = material.CreateInput("diffuseColor", pxr.Sdf.ValueTypeNames.Color3f)
    colour.Set(Gf.Vec3f(0.6, 0.9, 0.1))
    shader.CreateInput("diffuseColor", pxr.Sdf.ValueTypeNames.Color3f).ConnectToSource(colour)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    collider = UsdGeom.Cube.Define(stage, "/World/envs/env_0/arm/link1/collider")
    collider.CreatePurposeAttr("guide")                       # physics only: not drawn
    table = UsdGeom.Cube.Define(stage, "/World/envs/env_0/table")
    table.AddTranslateOp().Set(Gf.Vec3d(0.3, 0.0, -0.02))
    table.AddScaleOp().Set(Gf.Vec3f(0.6, 0.4, 0.02))
    table.CreateDisplayColorAttr([Gf.Vec3f(0.6, 0.45, 0.3)])
    hidden = UsdGeom.Sphere.Define(stage, "/World/hidden")
    hidden.MakeInvisible()
    return stage


def world_points(stage, path, points):
    matrix = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))).reshape(4, 4)
    return np.c_[points, np.ones(len(points))] @ matrix


def test_shapes_are_placed_on_their_bodies_exactly_where_usd_draws_them():
    stage = make_stage()
    meshes, geoms = isaac_scene.collect(stage, {"/World/envs/env_0/arm/link1": "arm/link1"}, cell=0.0)
    assert len(geoms) == 2                                    # shell and table; not the collider, not the hidden ball
    shell, table = sorted(geoms, key=lambda g: g["body"] is None)
    assert shell["body"] == "arm/link1" and table["body"] is None
    srgb = isaac_scene._srgb
    np.testing.assert_allclose(shell["rgba"], [srgb(0.6), srgb(0.9), srgb(0.1), 1.0], atol=1e-4)
    np.testing.assert_allclose(table["rgba"][:3], [srgb(0.6), srgb(0.45), srgb(0.3)], atol=1e-4)
    assert len(meshes[shell["mesh"]][1]) == 2                 # the quad, triangulated

    from scipy.spatial.transform import Rotation

    def place(geom, parent=np.eye(4)):
        w, x, y, z = geom["quat"]
        local = np.eye(4)
        local[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()
        local[:3, 3] = geom["pos"]
        vertices = meshes[geom["mesh"]][0].astype(float)
        return (parent @ local @ np.c_[vertices, np.ones(len(vertices))].T).T[:, :3]

    link = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(
        stage.GetPrimAtPath("/World/envs/env_0/arm/link1"))).reshape(4, 4).T   # column-vector convention
    expected = world_points(stage, "/World/envs/env_0/arm/link1/visuals/shell",
                            np.array([(0, 0, 0), (40, 0, 0), (40, 30, 0), (0, 30, 0)], float))[:, :3]
    got = place(shell, link)
    for point in expected:
        assert np.min(np.linalg.norm(got - point, axis=1)) < 1e-6
    corners = world_points(stage, "/World/envs/env_0/table",
                           np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float))[:, :3]
    got = place(table)
    for point in corners:
        assert np.min(np.linalg.norm(got - point, axis=1)) < 1e-6


def test_identical_meshes_are_sent_once():
    stage = make_stage()
    second = UsdGeom.Cube.Define(stage, "/World/envs/env_0/table2")
    second.AddTranslateOp().Set(Gf.Vec3d(2.0, 0.0, -0.02))
    second.AddScaleOp().Set(Gf.Vec3f(0.6, 0.4, 0.02))
    meshes, geoms = isaac_scene.collect(stage, {"/World/envs/env_0/arm/link1": "arm/link1"})
    tables = [g for g in geoms if g["body"] is None]
    assert len(tables) == 2 and tables[0]["mesh"] == tables[1]["mesh"] and len(meshes) == 2


def test_polygons_and_shapes():
    faces = isaac_scene._fan(np.array([3, 4, 5]), np.arange(12))
    assert faces.tolist() == [[0, 1, 2], [3, 4, 5], [7, 8, 9], [3, 5, 6], [7, 9, 10], [7, 10, 11]] or \
        sorted(map(tuple, faces.tolist())) == sorted([(0, 1, 2), (3, 4, 5), (3, 5, 6), (7, 8, 9), (7, 9, 10), (7, 10, 11)])
    stage = Usd.Stage.CreateInMemory()
    cylinder = UsdGeom.Cylinder.Define(stage, "/c")
    cylinder.CreateAxisAttr("X")
    cylinder.CreateRadiusAttr(0.1)
    cylinder.CreateHeightAttr(0.4)
    vertices, _ = isaac_scene.shape_triangles(cylinder.GetPrim())
    np.testing.assert_allclose(np.ptp(vertices, axis=0), [0.4, 0.2, 0.2], atol=1e-3)


@pytest.mark.skipif(not VRLB, reason="needs vr-leader-bench (VRLB=)")
def test_the_bench_draws_the_exported_stage_where_usd_has_it():
    sys.path.insert(0, VRLB)
    from vr_leader_bench.vr import stage as vr_stage

    stage = make_stage()
    meshes, geoms = isaac_scene.collect(stage, {"/World/envs/env_0/arm/link1": "arm/link1"}, cell=0.0)
    view = vr_stage.view(vr_stage.pack("lift_tube", "t", ["arm/link1"], meshes, geoms), log=lambda *_: None)
    link = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/World/envs/env_0/arm/link1"))
    t = link.ExtractTranslation()
    q = link.ExtractRotationQuat()
    view.apply({"bodies": {"arm/link1": [t[0], t[1], t[2], q.GetReal(), *q.GetImaginary()]}})
    import mujoco

    model, data = view.model, view.data
    expected = world_points(stage, "/World/envs/env_0/arm/link1/visuals/shell",
                            np.array([(0, 0, 0), (40, 0, 0), (40, 30, 0), (0, 30, 0)], float))[:, :3]
    shell = next(g for g in range(model.ngeom) if model.geom_bodyid[g] != 0)
    mesh = model.geom_dataid[shell]
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    got = data.geom_xpos[shell] + vertices @ data.geom_xmat[shell].reshape(3, 3).T
    for point in expected:
        assert np.min(np.linalg.norm(got - point, axis=1)) < 1e-5
    assert math.isclose(float(np.linalg.norm(got.mean(axis=0) - expected.mean(axis=0))), 0.0, abs_tol=1e-5)


def test_uv_texture_keeps_seams_and_local_paths_off_the_wire(tmp_path):
    from PIL import Image

    from ehsbench.arena.assets import _material
    from ehsbench.vr_render import _geometry

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    mesh = UsdGeom.Mesh.Define(stage, "/World/tape")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3, 2, 4])
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", pxr.Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
    coords = [(0, 0), (1, 0), (1, 1), (0.5, 0), (0, 1)]
    uv.Set(coords)
    path = tmp_path / "label.png"
    Image.new("RGB", (2, 2), "white").save(path)
    material = _material(stage, "/World/material", (1, 1, 1), texture=path)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

    textures = {}
    meshes, geoms = isaac_scene.collect(stage, {}, textures=textures)
    assert len(geoms) == 1 and "texture" not in geoms[0]
    v, f, counts, paths = _geometry(meshes, [dict(geoms[0], texture=textures[0])], [])
    assert paths == [str(path)]
    assert counts == [6, 0]
    np.testing.assert_array_equal(v[:, 11:13], coords)
    np.testing.assert_array_equal(v[:, 13], np.zeros(5))
    np.testing.assert_array_equal(f, [0, 1, 2, 3, 2, 4])
