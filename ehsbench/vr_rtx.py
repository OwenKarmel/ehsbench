"""Render a frozen copy of an Isaac stage from live PhysX poses in a separate Kit process."""

from __future__ import annotations

import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import traceback


def launch(gpu):
    # Resolve the VR codec before Kit prepends its own Python packages.
    # The pinned VR wheel includes libjpeg-turbo. Only the isolated worker
    # imports it here. A standalone Kit install can use its bundled codec.
    try:
        import cv2  # noqa: F401
    except ImportError:
        pass
    from isaacsim import SimulationApp

    experience = Path(os.environ["EXP_PATH"]) / "isaacsim.exp.base.python.kit"
    return SimulationApp(
        {"headless": True, "hide_ui": True, "disable_viewport_updates": True,
         "active_gpu": gpu, "multi_gpu": False, "sync_loads": True, "width": 640, "height": 480,
         "renderer": "RayTracedLighting",
         "extra_args": [
             "--/rtx/hydra/supportMultiTickRate=false",
             "--/app/hydraEngine/waitIdle=true",
             "--/app/updateOrder/checkForHydraRenderComplete=1000",
             "--/omni/replicator/asyncRendering=false",
             "--/rtx-transient/resourcemanager/texturestreaming/async=false",
             "--/app/runLoops/main/rateLimitEnabled=false",
             "--/app/runLoops/rendering_0/rateLimitEnabled=false",
             "--/app/asyncRendering=false",
             "--/app/asyncRenderingLowLatency=false",
             "--/renderer/multiGpu/enabled=false",
         ]}, experience=str(experience))


def camera_tiles(pixels, names, resolution):
    """Views into Kit's row-major RGBA tiles, valid until the next render."""
    width, height = resolution
    columns = math.ceil(math.sqrt(len(names)))
    rows = math.ceil(len(names) / columns)
    atlas = pixels.reshape(rows, height, columns, width, 4)
    return {name: atlas[i // columns, :, i % columns] for i, name in enumerate(names)}


class View:
    def __init__(self, app, file, paths, wrist, origin, names, quality, initial, tiled=False):
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        from ehsbench import rig
        from ehsbench.vr_cameras import CameraEncoder

        context = omni.usd.get_context()
        if not context.open_stage(file):
            raise RuntimeError(f"Kit could not open {file}")
        app.update()
        stage = context.get_stage()
        settings = carb.settings.get_settings()
        settings.set("/rtx/translucency/enabled", True)
        settings.set("/rtx/post/aa/op", 0)
        self.wrist = wrist
        self.origin = origin
        self.names = names
        self.encoder = CameraEncoder(quality, workers=min(len(names), 4))
        self.tiled = tiled and len(names) > 1
        self.bodies = {}
        self.cameras = {}
        self.products = {}
        # A child link's physics pose already includes its parent's pose.
        # Preserve authored scale and reset inheritance for each body.
        for name, path in paths.items():
            xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            scale = Gf.Transform(xform.ComputeLocalToWorldTransform(0)).GetScale()
            self.bodies[name] = (xform.MakeMatrixXform(), Gf.Matrix4d().SetScale(scale))
            xform.SetResetXformStack(True)
        width, height = rig.C270_RESOLUTION
        focal = 24.
        vertical = 2 * focal * math.tan(math.radians(rig.C270_VFOV_DEG) / 2)
        for name in names:
            cam = UsdGeom.Camera.Define(stage, "/EHSCameras/" + name)
            cam.CreateVerticalApertureAttr(vertical)
            cam.CreateHorizontalApertureAttr(vertical * width / height)
            cam.CreateFocalLengthAttr(focal)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.))
            self.cameras[name] = cam.MakeMatrixXform()
        self.set_poses(initial)
        rep.orchestrator.set_capture_on_play(False)
        # A single render product can sample the same calibrated camera
        # prims. Each tile retains the full sensor resolution.
        camera_paths = ["/EHSCameras/" + name for name in names]
        if self.tiled:
            products = {"atlas": rep.create.render_product_tiled(camera_paths, (width, height), force_new=True)}
        else:
            products = {name: rep.create.render_product(path, (width, height), force_new=True)
                        for name, path in zip(names, camera_paths, strict=True)}
        for name, product in products.items():
            annotation = rep.AnnotatorRegistry.get_annotator("rgb", device="cuda:0", do_array_copy=False)
            annotation.attach(product)
            self.products[name] = (product, annotation)
        app.update()
        # Prime the annotators and fully load materials before accepting
        # requests. No timeline advance or physics step occurs here.
        rep.orchestrator.step(rt_subframes=2, delta_time=0.)
        settings.set("/app/player/playSimulations", False)
        for _ in range(5):
            self.capture(initial)

    def set_poses(self, poses):
        from pxr import Gf, Sdf

        from ehsbench.vr_render import camera_poses, transforms

        cameras = camera_poses(poses, self.wrist, self.origin, self.names)
        matrices = transforms([poses[key] for key in self.bodies])
        # USD uses row vectors. Publish the whole snapshot to Hydra at once.
        with Sdf.ChangeBlock():
            for matrix, (op, scale) in zip(matrices, self.bodies.values(), strict=True):
                op.Set(scale * Gf.Matrix4d(*matrix.T.ravel().tolist()))
            for name, matrix in cameras.items():
                self.cameras[name].Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))

    def capture(self, poses):
        import omni.replicator.core as rep
        from ehsbench import rig

        self.set_poses(poses)
        # Wait for the current poses. A bare app update can read a previous
        # frame. Read each CUDA annotator before advancing Kit again.
        rep.orchestrator.step(rt_subframes=1, delta_time=0., wait_for_render=True)
        width, height = rig.C270_RESOLUTION
        if self.tiled:
            pixels = self.products["atlas"][1].get_data().numpy()
            images = camera_tiles(pixels, self.names, (width, height))
        else:
            images = {key: a.get_data().numpy().reshape(height, width, 4)
                      for key, (_, a) in self.products.items()}
        return self.encoder(images)

    def close(self):
        self.encoder.close()
        for product, annotator in self.products.values():
            annotator.detach(product)
            product.destroy()
        self.products.clear()


def readback_device(device, expected):
    pci = getattr(device, "pci_bus_id", None) or "unverified"
    if expected and (getattr(device, "uuid", None) or "").lower() != expected.lower():
        raise RuntimeError(f"RTX CUDA readback at {pci} does not match --rtx-cuda-pci")
    return pci


def serve(conn):
    app = view = None
    status = 0
    try:
        gpu, expected, *inputs = conn.recv()
        app = launch(gpu)
        view = View(app, *inputs)
        layout = "tiled" if view.tiled else "separate"
        # Kit's graphics index is independent of the process-local CUDA
        # ordinal. Report the actual readback card as a second check.
        _, annotation = next(iter(view.products.values()))
        device = getattr(annotation.get_data(), "device", None)
        pci = readback_device(device, expected)
        conn.send((True, f"Isaac RTX ({layout}, requested Kit GPU {gpu}, CUDA readback {pci})"))
        while True:
            conn.send((True, view.capture(conn.recv())))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        status = 1
        conn.send((False, traceback.format_exc()))
    finally:
        conn.close()
        if view is not None:
            view.close()
        if app is not None:
            app.close(exit_code=status)


if __name__ == "__main__":
    serve(Connection(int(sys.argv.pop(1))))
