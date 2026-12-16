"""Physical constraints missing from the B601-RS MJCF conversion."""

from __future__ import annotations

import numpy as np

from .. import robot


def shoulder_hulls(points: np.ndarray) -> dict[str, np.ndarray]:
    """Split the upper-arm collision mesh in link2 coordinates (metres).

    The 41 mm radius shoulder motor has a plug on +X and lugs on ±Y. A
    single hull bridges them, filling the 0.77 mm gap to the green wrist
    cover when folded. Include overlapping roots of the protrusions so
    there are no seams between the convex pieces.
    """
    x, y = points[:, :2].T
    return {
        "housing": points[(x <= 0) | (np.hypot(x, y) <= 0.04101)],
        "plug": points[(x > 0.033) & (np.abs(y) < 0.0126)],
        "lower_lug": points[(x > 0.012) & (x < 0.019) & (y < -0.035)],
        "upper_lug": points[(x >= 0) & (x < 0.030) & (y > 0.032)],
    }


def _stop_colliders(shoulder, wrist) -> None:
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    import trimesh

    def collider(body):
        # The MJCF importer instances each collision mesh even for a non-instanced robot.
        path = body.GetPath().AppendChild(body.GetName())
        stage = body.GetStage()
        stage.GetPrimAtPath(path).SetInstanceable(False)
        shape = stage.GetPrimAtPath(path.AppendChild(body.GetName()))
        if not shape.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Missing B601-RS collision mesh under {path}")
        return shape

    def contact_margin(shape):
        # The sum must stay below the mechanical clearance at rest.
        PhysxSchema.PhysxCollisionAPI.Apply(shape).CreateContactOffsetAttr(0.00025)

    original = collider(shoulder)
    contact_margin(collider(wrist))
    points = np.asarray(UsdGeom.Mesh(original).GetPointsAttr().Get())
    material, _ = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial("physics")
    UsdPhysics.CollisionAPI(original).CreateCollisionEnabledAttr(False)
    for name, vertices in shoulder_hulls(points).items():
        hull = trimesh.convex.convex_hull(vertices)
        mesh = UsdGeom.Mesh.Define(shoulder.GetStage(), shoulder.GetPath().AppendChild(f"stop_{name}"))
        mesh.CreatePointsAttr(hull.vertices.astype(np.float32))
        mesh.CreateFaceVertexCountsAttr([3] * len(hull.faces))
        mesh.CreateFaceVertexIndicesAttr(hull.faces.astype(np.int32).ravel())
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
        mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        contact_margin(prim)
        if material:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def _filter_self_contacts(stage) -> None:
    """Keep just the shoulder/wrist pair within each copy of the arm.

    The importer nests rigid bodies. Filtering the upper arm against the
    forearm at body level would also filter out its descendant, the wrist.
    Target individual collision shapes so that unrelated bearings remain
    free, and contacts with the other arm and the world are unchanged.
    """
    from pxr import Usd, UsdPhysics

    paths = [p.GetPath() for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
             if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    shapes = []
    for path in paths:
        shape = stage.GetPrimAtPath(path)
        if shape.IsInstanceProxy():
            shape.GetParent().SetInstanceable(False)
            shape = stage.GetPrimAtPath(path)
        body = shape.GetParent()
        while not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        shapes.append((body.GetName(), shape))
    for i, (link, shape) in enumerate(shapes):
        blocked = [other.GetPath() for name, other in shapes[i+1:]
                   if name != link and {link, name} != {"link2", "link5"}]
        if blocked:
            UsdPhysics.FilteredPairsAPI.Apply(shape).CreateFilteredPairsRel().SetTargets(blocked)


def configure(stage) -> None:
    """Enable the wrist stop and link both finger racks to the pinion within one arm."""
    from pxr import PhysxSchema, UsdPhysics

    bodies, slides = {}, {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies[prim.GetName()] = prim
        if prim.IsA(UsdPhysics.PrismaticJoint):
            slides[prim.GetName()] = prim

    _stop_colliders(bodies["link2"], bodies["link5"])
    _filter_self_contacts(stage)

    # PhysX uses q_finger + gearing * q_motor + offset = 0. The slide
    # axes already oppose each other. For single-DOF joints the instance
    # token is required but does not select a physical axis.
    master = slides[robot.GRIPPER_JOINT]
    for name, ratio in robot.GRIPPER_MIMIC:
        follower = slides[name]
        follower.RemoveAPI(UsdPhysics.DriveAPI, UsdPhysics.Tokens.linear)
        mimic = PhysxSchema.PhysxMimicJointAPI.Apply(follower, UsdPhysics.Tokens.rotX)
        mimic.CreateReferenceJointRel().SetTargets([master.GetPath()])
        mimic.CreateGearingAttr(-ratio)
        mimic.CreateOffsetAttr(0.0)
        mimic.CreateNaturalFrequencyAttr(0.0)  # hard mechanical coupling
