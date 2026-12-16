"""EHSBench camera calibration, mounts and lighting for offscreen views."""

from functools import partial

import numpy as np
from isaac_camera_streams import render
from isaac_camera_streams.render import OpaqueMeshes, _geometry, transforms

from . import rig


def projection():
    return render.projection(rig.C270_RESOLUTION, rig.C270_VFOV_DEG)


def looking_at(eye, target):
    pose = np.eye(4)
    pose[:3, :3] = rig.look_at_matrix(eye, target)
    pose[:3, 3] = eye
    return pose


def camera_poses(poses, wrist, origin, names):
    """Return camera-to-world matrices in the rig's OpenGL convention."""
    result = {}
    for cam in rig.FIXED_CAMERAS:
        if cam.name in names:
            result[cam.name] = looking_at(np.add(origin, cam.pos), np.add(origin, cam.look_at))
    for cam in rig.WRIST_CAMERAS:
        if cam.name in names:
            body = f"{cam.arm}_arm/{wrist['parent']}"
            mount = transforms([*wrist["pos"], *wrist["quat_wxyz"]])[0]
            result[cam.name] = transforms(poses[body])[0] @ mount
    return {name: result[name] for name in names}


class StageRenderer(render.StageRenderer):
    def __init__(self, meshes, geoms, bodies, wrist, origin, names, quality, samples=4):
        light = np.add(rig.room_to_table(rig.ROOM_CEILING_LIGHT_R), origin)
        target = np.add(origin, (0.28, 0, 0.04))
        super().__init__(meshes, geoms, bodies, names, quality, resolution=rig.C270_RESOLUTION,
                         projection=projection(), light_pose=looking_at(light, target), samples=samples,
                         camera_poses=partial(camera_poses, wrist=wrist, origin=origin, names=names))
