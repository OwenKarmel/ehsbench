"""The B601 bottle scene in Isaac Lab (PhysX), built from assets/tasks/b601_bottle/task.json, and a scripted unscrew.

Builds: the bench, the technician and bench props (task.json scenery, visual only), the B601 from its URDF with
gravity compensated (as its controller would), the bottle and cap from tools/build_bottle_usd.py (SDF thread),
and the `top_left` and `wrist` cameras. Then, with --unscrew, the arm grasps the cap, unscrews it in two twists
(joint6 spans under one turn) and lifts it off, following joint waypoints from tools/b601_bottle_waypoints.py.

Run with Isaac Lab's Python on a GPU you have checked is free:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 <isaac python> tools/isaac_b601_bottle.py \\
        --frames <dir> --unscrew

Prints PASS/FAIL for the task's success rule and a JSON summary; --frames saves both cameras' images at the
start and at the end of each waypoint.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys

from isaaclab.app import add_launcher_args, launch_simulation

REPO = Path(__file__).resolve().parents[3]
TASK_DIR = REPO / "assets" / "tasks" / "b601_bottle"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--frames", type=Path, help="save camera images here")
parser.add_argument("--unscrew", action="store_true", help="run the scripted unscrew and check success")
parser.add_argument("--cameras", action="store_true", help="spawn and render the top_left and wrist cameras")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.cameras or args.frames is not None   # read by the Kit launcher

# Arm drives: guesses until matched to the real arm's position mode (see task.json robot.drives).
ARM_DRIVES = {"joint1": (400, 25, 27), "joint2": (500, 30, 27), "joint3": (400, 25, 27),
              "joint4": (80, 4, 7), "joint5": (80, 4, 7), "joint6": (60, 3, 7)}
FINGER_DRIVE = (2000.0, 40.0, 40.0)   # N/m, N s/m, N: about 30 N of squeeze on the 31.6 mm cap


def xyzw(wxyz):
    w, x, y, z = wxyz
    return (x, y, z, w)


def add_scenery(stage, items):
    """task.json scenery primitives as plain USD geometry (no physics)."""
    from pxr import Gf, UsdGeom, Vt

    UsdGeom.Xform.Define(stage, "/World/scenery")
    for index, item in enumerate(items):
        name = re.sub(r"[^A-Za-z0-9_]", "_", item["name"]) or f"geom_{index}"   # USD prim names
        path = f"/World/scenery/{name}"
        kind, size = item["type"], item["size"]
        if kind == "box":
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(2.0)
            scale = size
        elif kind in ("sphere", "ellipsoid"):
            geom = UsdGeom.Sphere.Define(stage, path)
            geom.CreateRadiusAttr(1.0)
            scale = size if kind == "ellipsoid" else [size[0]] * 3
        elif kind == "cylinder":
            geom = UsdGeom.Cylinder.Define(stage, path)
            geom.CreateRadiusAttr(size[0])
            geom.CreateHeightAttr(2 * size[1])
            geom.CreateAxisAttr("Z")
            scale = None
        elif kind == "capsule":
            geom = UsdGeom.Capsule.Define(stage, path)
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


def find_prim(stage, root: str, name: str) -> str:
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if path.startswith(root) and prim.GetName() == name:
            return path
    raise RuntimeError(f"no prim named {name} under {root}")


def pinhole(fovy_deg: float, width: int, height: int):
    import isaaclab.sim as sim_utils

    h_aperture = 20.955
    v_aperture = h_aperture * height / width
    focal = v_aperture / (2 * math.tan(math.radians(fovy_deg) / 2))
    return sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=h_aperture,
                                      clipping_range=(0.01, 20.0))


def main():
    # Only what the simulation config needs before launch: anything that loads pxr (assets, sensors) must wait
    # for the app, or the RTX renderer fails to load its USD libraries.
    import isaaclab.sim as sim_utils
    from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
    from isaaclab_physx.physics import PhysxCfg

    spec = json.loads((TASK_DIR / "task.json").read_text())
    phys = spec["physics_physx"]
    sim_cfg = sim_utils.SimulationCfg(
        device=args.device, dt=phys["dt"], gravity=(0.0, 0.0, -9.81),
        physics=PhysxCfg(solver_type=1, max_position_iteration_count=phys["position_iterations"],
                         max_velocity_iteration_count=phys["velocity_iterations"], bounce_threshold_velocity=0.2,
                         friction_offset_threshold=0.01, friction_correlation_distance=0.00625,
                         gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**23,
                         gpu_collision_stack_size=2**28, gpu_max_num_partitions=phys["gpu_max_num_partitions"]),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
    )
    with launch_simulation(sim_cfg, args):
        import cv2
        import numpy as np
        import torch

        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import SimulationContext
        import isaaclab.utils.math as math_utils
        from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

        sim = SimulationContext(sim_cfg)
        sim.set_camera_view(eye=[1.3, -1.2, 1.6], target=[0.4, 0.2, 0.85])
        stage = sim_utils.get_current_stage()

        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/ground", ground)
        light = sim_utils.DomeLightCfg(intensity=600.0, color=(0.95, 0.95, 1.0))
        light.func("/World/dome", light)
        sun = sim_utils.DistantLightCfg(intensity=1200.0, angle=1.0)
        sun.func("/World/sun", sun, orientation=(0.2, 0.1, 0.0, 0.97))
        table = spec["table"]
        bench = sim_utils.CuboidCfg(
            size=tuple(2 * h for h in table["half_extents"]), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=RigidBodyMaterialCfg(static_friction=table["friction"], dynamic_friction=table["friction"]),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.82, 0.83, 0.80)))
        bench.func("/World/bench", bench, translation=tuple(table["center"]))
        add_scenery(stage, [s for s in spec["scenery"] if s["name"] != "bench_top"])

        robot_spec = spec["robot"]
        ready = dict(zip([f"joint{i}" for i in range(1, 7)], robot_spec["ready"]))
        robot = Articulation(ArticulationCfg(
            prim_path="/World/b601",
            spawn=sim_utils.UrdfFileCfg(
                asset_path=str(REPO / robot_spec["urdf"]), fix_base=True, merge_fixed_joints=False,
                joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                    gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=5.0),
                articulation_props=[PhysxArticulationCfg(enabled_self_collisions=False,
                                                         solver_position_iteration_count=192,
                                                         solver_velocity_iteration_count=1)],
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=tuple(robot_spec["base"]["pos"]),
                joint_pos={**ready, "finger_left": 0.05, "finger_right": -0.05}),
            actuators={
                **{j: ImplicitActuatorCfg(joint_names_expr=[j], stiffness=kp, damping=kd, effort_limit_sim=effort)
                   for j, (kp, kd, effort) in ARM_DRIVES.items()},
                "fingers": ImplicitActuatorCfg(joint_names_expr=["finger_.*"], stiffness=FINGER_DRIVE[0],
                                               damping=FINGER_DRIVE[1], effort_limit_sim=FINGER_DRIVE[2]),
            },
        ))
        bottle_pos = spec["bottle"]["pos"]
        bottle = RigidObject(RigidObjectCfg(
            prim_path="/World/bottle", spawn=sim_utils.UsdFileCfg(usd_path=str(TASK_DIR / "usd" / "bottle.usda")),
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(bottle_pos))))
        seated = spec["thread"]["seated_cap_z_in_bottle_frame"]
        cap = RigidObject(RigidObjectCfg(
            prim_path="/World/cap", spawn=sim_utils.UsdFileCfg(usd_path=str(TASK_DIR / "usd" / "cap.usda")),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(bottle_pos[0], bottle_pos[1], bottle_pos[2] + seated))))

        cameras = {}
        if args.enable_cameras:
            end_link = find_prim(stage, "/World/b601", "end_link")
            for name, c in spec["cameras"].items():
                parent = "/World" if c["parent"] == "world" else end_link
                w, h = c["resolution"]
                cameras[name] = Camera(CameraCfg(
                    prim_path=f"{parent}/{name}_cam", update_period=0.0, width=w, height=h, data_types=["rgb"],
                    spawn=pinhole(c["fovy_deg"], w, h),
                    offset=CameraCfg.OffsetCfg(pos=tuple(c["pos"]), rot=xyzw(c["quat_wxyz"]), convention="opengl")))

        sim.reset()
        dt = sim.get_physics_dt()
        print("[b601_bottle] joints:", robot.joint_names)
        arm_ids = [robot.joint_names.index(f"joint{i}") for i in range(1, 7)]
        left, right = robot.joint_names.index("finger_left"), robot.joint_names.index("finger_right")
        end_id = robot.body_names.index("end_link")
        pinch_offset = torch.tensor([robot_spec["pinch_site"]["pos"]], device=sim.device)

        def command(q, grip):
            target = torch.zeros(1, len(robot.joint_names), device=sim.device)
            target[0, arm_ids] = torch.tensor(q, device=sim.device, dtype=torch.float32)
            target[0, left], target[0, right] = grip, -grip
            robot.set_joint_position_target_index(target=target)

        def step(render=False):
            for asset in (robot, bottle, cap):
                asset.write_data_to_sim()
            sim.step(render=render)
            for asset in (robot, bottle, cap):
                asset.update(dt)
            for camera in cameras.values():
                camera.update(dt)

        def save(tag):
            if not args.frames or not cameras:
                return
            args.frames.mkdir(parents=True, exist_ok=True)
            for _ in range(3):   # let the renderer catch up with the pose
                step(render=True)
            for name, camera in cameras.items():
                rgb = camera.data.output["rgb"]
                rgb = rgb.torch if hasattr(rgb, "torch") else rgb
                image = rgb[0, ..., :3].detach().cpu().numpy().astype(np.uint8)
                cv2.imwrite(str(args.frames / f"{tag}_{name}.png"), image[..., ::-1])

        x_axis = torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)
        z_axis = torch.tensor([[0.0, 0.0, 1.0]], device=sim.device)
        track = {"turn": 0.0, "yaw": None}

        def cap_state():
            """Cap height above its seat and turns (anticlockwise +) relative to the bottle; bottle tilt."""
            bq, cq = bottle.data.root_quat_w.torch, cap.data.root_quat_w.torch
            rel = math_utils.quat_mul(math_utils.quat_inv(bq), cq)
            x = math_utils.quat_apply(rel, x_axis)[0]
            yaw = math.atan2(float(x[1]), float(x[0]))
            if track["yaw"] is not None:
                track["turn"] += ((yaw - track["yaw"] + math.pi) % (2 * math.pi) - math.pi) / (2 * math.pi)
            track["yaw"] = yaw
            local = math_utils.quat_apply(math_utils.quat_inv(bq),
                                          (cap.data.root_pos_w.torch - bottle.data.root_pos_w.torch))[0]
            up = math_utils.quat_apply(bq, z_axis)[0]
            return {"rise_mm": (float(local[2]) - seated) * 1e3, "off_axis_mm": float(torch.linalg.norm(local[:2])) * 1e3,
                    "turns": track["turn"], "bottle_tilt_deg": math.degrees(math.acos(min(1.0, float(up[2])))),
                    "bottle_moved_mm": float(torch.linalg.norm(bottle.data.root_pos_w.torch[0, :2]
                                                               - torch.tensor(bottle_pos[:2], device=sim.device))) * 1e3}

        command(robot_spec["ready"], 0.05)
        for _ in range(int(1.0 / dt)):
            step()
        cap_state()
        save("00_ready")
        summary = {"ready": cap_state()}
        if args.unscrew:
            from b601_bottle_waypoints import waypoints

            from b601_bottle_waypoints import GRASP_BELOW_TOP, TWIST_END, TWIST_START, solve
            import mujoco

            points, residuals = waypoints(bottle_pos[:2])
            ik_model = mujoco.MjModel.from_xml_path(str(TASK_DIR / "b601_bottle.xml"))
            ik_data = mujoco.MjData(ik_model)

            def retarget(name, q):
                """After a release, aim at where the cap is now, as an operator would."""
                if name not in ("back", "regrip", "twist2", "lift"):
                    return q
                top = cap.data.root_pos_w.torch[0].cpu().numpy()   # same world frame and base pose as the IK model
                z = top[2] - GRASP_BELOW_TOP + {"back": 0.0, "regrip": 0.0, "twist2": 0.0015, "lift": 0.05}[name]
                j6 = TWIST_START if name in ("back", "regrip") else TWIST_END
                solved, err, tilt = solve(ik_model, ik_data, np.array([top[0], top[1], z]), j6, q)
                return solved if err < 1e-3 else q

            current = np.array(robot_spec["ready"], float)
            grip = 0.05
            for index, (name, q, target_grip, seconds) in enumerate(points[1:], start=1):
                q = retarget(name, np.array(q, float))
                tilts = []
                n = max(int(seconds / dt), 1)
                for k in range(n):
                    a = (k + 1) / n
                    command(current + a * (q - current), grip + a * (target_grip - grip))
                    step()
                    if k % 12 == 0:
                        tilts.append(round(cap_state()["bottle_tilt_deg"], 2))
                current, grip = q, target_grip
                state = cap_state()
                measured = robot.data.joint_pos.torch[0, arm_ids].cpu().numpy()
                state["joint_error_deg"] = float(np.degrees(np.abs(measured - q).max()))
                link_pos, link_quat = robot.data.body_pos_w.torch[0, end_id], robot.data.body_quat_w.torch[0, end_id]
                pinch = link_pos + math_utils.quat_apply(link_quat[None], pinch_offset)[0]
                cap_mid = cap.data.root_pos_w.torch[0] + torch.tensor([0, 0, -0.0088], device=sim.device)
                state["pinch_to_cap_mm"] = float(torch.linalg.norm(pinch - cap_mid)) * 1e3
                summary[name] = state
                print(f"[b601_bottle] {name:8s} cap rise {state['rise_mm']:7.2f} mm  turns {state['turns']:+.3f}  "
                      f"off axis {state['off_axis_mm']:5.1f} mm  bottle tilt {state['bottle_tilt_deg']:5.2f} deg  "
                      f"moved {state['bottle_moved_mm']:5.1f} mm  joint err {state['joint_error_deg']:.2f} deg  "
                      f"pinch-cap {state['pinch_to_cap_mm']:.1f} mm")
                if max(tilts, default=0) > 2:
                    print(f"             bottle tilt every 0.1 s: {tilts}")
                save(f"{index:02d}_{name}")
            for _ in range(int(spec["success"]["hold_s"] / dt)):
                step()
            final = cap_state()
            # Then swing the arm back to ready and let go, to see the bottle stand on its own.
            away = np.array(robot_spec["ready"], float)
            n = int(2.0 / dt)
            for k in range(n):
                command(current + (k + 1) / n * (away - current), 0.05)
                step()
            for _ in range(int(1.0 / dt)):
                step()
            summary["after_ready"] = cap_state()
            print(f"[b601_bottle] arm back at ready: bottle tilt {summary['after_ready']['bottle_tilt_deg']:.2f} deg")
            save("11_after")
            rule = spec["success"]
            ok = ((final["rise_mm"] > rule["cap_rise"] * 1e3 or final["off_axis_mm"] > rule["cap_off_axis"] * 1e3)
                  and final["bottle_tilt_deg"] < 20)
            summary["success"] = ok
            print(f"{'PASS' if ok else 'FAIL'} unscrew: cap {final['rise_mm']:.1f} mm above its seat, "
                  f"{final['turns']:+.2f} turns, bottle tilt {final['bottle_tilt_deg']:.1f} deg")
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
