"""Bind the EHSBench camera rig to the isolated Isaac RTX worker."""

from functools import partial
from multiprocessing.connection import Connection
import sys

from isaac_camera_streams import rtx
from isaac_camera_streams.rtx import camera_tiles, readback_device


class View(rtx.View):
    def __init__(self, app, file, paths, wrist, origin, names, quality, initial, tiled=False):
        from . import rig
        from .vr_render import camera_poses

        super().__init__(app, file, paths, names, quality, initial, resolution=rig.C270_RESOLUTION,
                         vfov_deg=rig.C270_VFOV_DEG, tiled=tiled,
                         camera_poses=partial(camera_poses, wrist=wrist, origin=origin, names=names))


if __name__ == "__main__":
    rtx.serve(Connection(int(sys.argv.pop(1))), View)
