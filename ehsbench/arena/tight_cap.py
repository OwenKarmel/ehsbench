"""Silicone pad collision surfaces and torque-limited cap seating for the tight variants."""
from __future__ import annotations

import math

import numpy as np

from .. import geometry as geo

# Fraction of the seated breakaway torque. Thread contacts are active throughout.
PROFILE = ((0., 1.), (1., 32/35), (2., 25/35), (3., 15/35), (5., 5/35), (8., 0.))


def resistance(angle: float, peak: float) -> float:
    """Additional twist friction limit in Nm as a function of net unscrewing in radians."""
    degrees = math.degrees(angle)
    if degrees <= 0:
        return peak
    for (a, u), (b, v) in zip(PROFILE, PROFILE[1:]):
        if degrees < b:
            return peak * (u + (v - u) * (degrees - a) / (b - a))
    return 0.


def add_pads(stage):
    """Recess the rigid finger tips by 2 mm to preserve the original 0–100 mm aperture."""
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade, Vt

    from .assets import _physx, _physics_material

    root = str(stage.GetDefaultPrim().GetPath()) + "/Physics/"
    pad = _physics_material(stage, root + "Silicone", 1.6)
    UsdPhysics.MaterialAPI(pad.GetPrim()).GetDynamicFrictionAttr().Set(1.2)
    _physx(pad.GetPrim(), "PhysxMaterialAPI", "physxMaterial",
           compliantContactStiffness=50000., compliantContactDamping=60.)
    plastic = _physics_material(stage, root + "FingerPlastic", .6)
    for side, sign in (("left", -1), ("right", 1)):
        for part in ("front", "mid", "rear", "carriage", "stop"):
            name = f"gripper_{side}_{part}_collision"
            frame = next(p for p in stage.Traverse() if p.GetName() == name)
            frame.SetInstanceable(False)
            shape = frame.GetChild(name)
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(plastic, materialPurpose="physics")
            if part != "front":
                continue
            mesh = UsdGeom.Mesh(shape)
            points = np.array(mesh.GetPointsAttr().Get())
            points[:, 1] = sign * np.maximum(sign * points[:, 1], .002)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
            mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((points.min(0), points.max(0)))))
            block = UsdGeom.Cube.Define(stage, frame.GetPath().AppendChild("silicone_pad"))
            block.CreateSizeAttr(1.)
            block.AddTranslateOp().Set(Gf.Vec3d(-.015, sign * .001, 0.))
            block.AddScaleOp().Set(Gf.Vec3f(.030, .002, .009))
            block.CreatePurposeAttr(UsdGeom.Tokens.guide)
            prim = block.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad, materialPurpose="physics")


class Seal:
    """A free D6 joint with a torque-limited zero-speed twist drive.

    PhysX solves the brake against the applied torque in the same substep. No imposed
    rotation, axial constraint, or explicit torque kick on the very light cap.
    """
    def __init__(self, env):
        from pxr import Gf, UsdPhysics

        base = env.env.unwrapped
        stage = base.sim.stage
        root = base.scene.env_prim_paths[0]
        joint = UsdPhysics.Joint.Define(stage, root + "/seal")
        joint.CreateBody0Rel().SetTargets([root + "/vessel"])
        joint.CreateBody1Rel().SetTargets([root + "/cap"])
        self.joint = joint.GetPrim()
        joint.CreateCollisionEnabledAttr(True)
        joint.CreateExcludeFromArticulationAttr(True)
        self.height = geo.VESSELS[env.spec.vessel].seated_cap_z
        joint.CreateLocalPos0Attr(Gf.Vec3f(0., 0., self.height))
        # Orient the D6 twist axis (+X) along both bodies' local +Z.
        rotation = Gf.Quatf(math.sqrt(.5), 0., -math.sqrt(.5), 0.)
        joint.CreateLocalRot0Attr(rotation)
        joint.CreateLocalRot1Attr(rotation)
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "rotX")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.)
        drive.CreateDampingAttr(100.)
        drive.CreateTargetVelocityAttr(0.)
        self.peak = env.spec.seal_torque_nm
        self.limit = drive.CreateMaxForceAttr(self.peak)
        self.views = [env.scene[name].root_view for name in ("vessel", "cap")]
        self.reset()

    def reset(self):
        self.yaw = self.angle = 0.
        self.torque = self.peak
        self.joint.SetActive(True)
        self.limit.Set(self.peak)

    def update(self):
        import torch
        import warp as wp

        v, c = torch.cat([wp.to_torch(view.get_transforms()).reshape(1, 7)
                          for view in self.views]).cpu().numpy().astype(float)
        self.observe(v, c)

    def observe(self, v, c):
        """Track relative twist from two PhysX poses (xyz, quaternion xyzw)."""
        # Use the twist part of inverse(vessel) * cap. Unwrap through multiple turns
        # so crossing 360 degrees cannot accidentally re-engage the brake.
        x, y, z, w = v[3:]
        a, b, d, e = c[3:]
        yaw = 2 * math.atan2(w*d - z*e - x*b + y*a, x*a + y*b + z*d + w*e)
        self.angle += math.remainder(yaw - self.yaw, math.tau)
        self.yaw = yaw
        axis = np.array([2*(x*z + w*y), 2*(y*z - w*x), 1 - 2*(x*x + y*y)])
        offset = c[:3] - v[:3] - axis * self.height
        # Disengage if the cap leaves the seat by translation or lateral deflection.
        torque = resistance(self.angle, self.peak) if offset @ offset < .0015**2 else 0.
        # When loose, deactivate the brake entirely. Thread collisions continue
        # to act. Re-enable on a return to the seat.
        changed = bool(torque) != bool(self.torque)
        if changed:
            self.joint.SetActive(bool(torque))
        if changed or abs(torque - self.torque) > .0001:
            if torque:
                self.limit.Set(torque)
            self.torque = torque
