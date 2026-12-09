#!/usr/bin/env python
"""Generate assets/tasks/b601_pickup/task.json and b601rs_pickup/task.json: the SO-101 pickup with a reBot B601.

The table, rack, tube, physics and success rule are copied from assets/tasks/so101_pickup/task.json (the AutoBio
scene validated with a scripted expert), and the meshes are referenced from there. What changes is the robot:

  * base: the B601 reaches 767 mm and its ready pose puts the finger pads 0.30 m in front of the base, so it stands
    at x = BASE_X (an IK sweep with a top-down grasp: all 25 slots are reachable from x = -0.35 to -0.26, only 20
    of 25 at -0.40). The rack's rows are 0.24 to 0.37 m from it.
  * joints: ranges from the MJCF, drives chosen here (the source has none; see DRIVES), both fingers
  * jaws: the two finger links (the contact sensors and the success rule look at them)
  * cameras: the same world "rear" camera, moved back with the base; "wrist" on end_link, looking out of the gripper

The B601-RS (`rs`) is the same procedure on the RS follower model (assets/robots/b601rs/b601rs.xml): its joint
names, ranges (robots/b601rs.py: the tighter of the URDF's and MotorBridge Studio's), RobStride effort limits (36 N·m
on joints 1-3, 14 N·m on 4-6, from the URDF), ready pose, gripper joints (joint7 and both fingers driven to the
same target), and the real arm's D405 wrist camera (the RS MJCF's `wrist_rgb`, on gripper_end).

Run from the repo root:  python tools/build_b601_task.py [dm|rs|all]   (default: all)
"""
import sys
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "assets/tasks/so101_pickup/task.json"

BASE_X = -0.30
# Position drives (N·m/rad, N·m·s/rad; fingers N/m, N·s/m). The DM4340P (joints 1-3, 27 N·m peak) and DM4310
# (joints 4-6, 7 N·m peak) have no published position-mode gains here, so these are tuned for a stiff but
# unoscillating response at the 50 Hz command rate; effort limits are the URDF's.
DRIVES = {
    "joint1": (300.0, 15.0, 27.0), "joint2": (300.0, 15.0, 27.0), "joint3": (300.0, 15.0, 27.0),
    "joint4": (60.0, 3.0, 7.0), "joint5": (60.0, 3.0, 7.0), "joint6": (60.0, 3.0, 7.0),
    "finger_left": (1000.0, 20.0, 8.0), "finger_right": (1000.0, 20.0, 8.0),
}
RANGES = {"joint1": (-2.8, 2.8), "joint2": (-3.14, 0.0), "joint3": (-3.14, 0.0), "joint4": (-1.87, 1.57),
          "joint5": (-1.57, 1.57), "joint6": (-3.14, 3.14), "finger_left": (0.0, 0.05), "finger_right": (-0.05, 0.0)}
READY = [0.0, -1.71, -1.35, 1.21, 0.0, 0.0]  # robots/b601.py

# B601-RS. Arm gains as the DM's, effort limits from the RS URDF. joint7 is a 10 g coupler with nothing on it, so
# its drive is soft; the fingers carry the grip.
# Each finger squeezes with at most RS_GRIP_FORCE_N (the tube weighs 34 g; the URDF's 8 N let it snap shut hard), and
# the gripper's target moves no faster than the real one's: MotorBridge drives its motor at 1.0 rad/s
# (followers/b601rs_motorbridge.py DEFAULT_SPEED, also the maximum), and the calibration maps rad_per_m motor radians to
# a metre of finger travel. About 8 mm/s: a full stroke takes 6 s. The follower applies it to the target ("max_speed",
# followers/isaaclab_arena.py); a PhysX joint velocity cap instead let the fingers slip on the cap (2/4 pickups).
RS_GRIP_FORCE_N = 5.0
RS_GRIPPER_MOTOR_SPEED = 1.0  # rad/s
RS_CALIBRATION = ROOT / "config" / "b601rs_motor_calibration.json"
RS_DRIVES = {
    "joint1": (300.0, 15.0, 36.0), "joint2": (300.0, 15.0, 36.0), "joint3": (300.0, 15.0, 36.0),
    "joint4": (60.0, 3.0, 14.0), "joint5": (60.0, 3.0, 14.0), "joint6": (60.0, 3.0, 14.0),
    "joint7": (100.0, 2.0, RS_GRIP_FORCE_N), "joint_left": (1000.0, 20.0, RS_GRIP_FORCE_N),
    "joint_right": (1000.0, 20.0, RS_GRIP_FORCE_N),
}
RS_GRIPPER_JOINTS = ("joint7", "joint_left", "joint_right")
RS_RANGES = {"joint1": (-2.53, 2.53), "joint2": (0.0, 2.96), "joint3": (0.0, 3.14), "joint4": (-1.39, 1.57),
             "joint5": (-1.57, 1.57), "joint6": (-1.57, 1.57), "joint7": (0.0, 0.05), "joint_left": (0.0, 0.05),
             "joint_right": (0.0, 0.05)}
RS_READY = [0.0, 1.7467, 1.5104, -1.3345, 0.0, 0.0]  # robots/b601rs.py
# The RS MJCF's wrist_rgb camera (the real arm's RealSense D405) in gripper_end, MuJoCo camera frame.
RS_WRIST_CAMERA = {"pos": [-0.108727455312, 0.00907532251669, 0.107614316844],
                   "quat_wxyz": [-0.611836406866, -0.348746267763, 0.349674379214, 0.617867364792], "fovy_deg": 62.82}

ARMS = {
    "dm": {"task": "b601_pickup", "name": "b601", "label": "reBot B601", "drives": DRIVES, "ranges": RANGES,
           "ready": READY, "end_body": "end_link", "jaw_bodies": ["finger_left_link", "finger_right_link"],
           "model": "assets/robots/b601/b601.xml (MJCF from tools/build_b601.py; Isaac Lab's MjcfConverter)"},
    "rs": {"task": "b601rs_pickup", "gripper_joints": RS_GRIPPER_JOINTS, "name": "b601rs", "label": "reBot B601-RS", "drives": RS_DRIVES,
           "ranges": RS_RANGES, "ready": RS_READY, "end_body": "gripper_end", "jaw_bodies": ["gripper_left", "gripper_right"],
           "model": "assets/robots/b601rs/b601rs.xml (MJCF from tools/build_b601.py; Isaac Lab's MjcfConverter)"},
}


def wxyz(rotation_matrix) -> list[float]:
    x, y, z, w = Rotation.from_matrix(rotation_matrix).as_quat()
    return [round(float(v), 8) for v in (w, x, y, z)]


def build(arm_key: str):
    arm = ARMS[arm_key]
    spec = json.loads(SRC.read_text())
    spec["task"] = arm["task"]
    spec["source"] = f"assets/tasks/so101_pickup/task.json with the {arm['label']} as the robot; tools/build_b601_task.py"
    spec.pop("teleop_hint", None)

    def reroute(node):  # meshes stay in the SO-101 task's directory
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "file" and isinstance(value, str) and value.startswith("meshes/"):
                    node[key] = "../so101_pickup/" + value
                else:
                    reroute(value)
        elif isinstance(node, list):
            for value in node:
                reroute(value)

    reroute(spec["rack"])
    reroute(spec["tube"])

    spec["robot"] = {
        "name": arm["name"],
        "model": arm["model"],
        "base": {"pos": [BASE_X, 0.0, spec["table"]["top_height"]], "quat_wxyz": [1.0, 0.0, 0.0, 0.0]},
        "joints": [
            {"name": name, "range": list(arm["ranges"][name]), "damping": 0.8, "armature": 0.01, "frictionloss": 0.0,
             "actuator": {"type": "position", "kp": kp, "kv": kv, "force_range": [-effort, effort],
                          "ctrl_range": list(arm["ranges"][name])}}
            for name, (kp, kv, effort) in arm["drives"].items()
        ],
        "ready": arm["ready"],
        "ready_perturbation": None,
        "gripper_at_reset": 0.05,
        "tcp_site": {"body": arm["end_body"], "pos": [-0.015, 0.0, 0.0], "note": "`pinch`: +x approach, +y the finger_left opening direction"},
        "jaw_bodies": arm["jaw_bodies"],
    }

    if arm.get("gripper_joints"):
        calibration = json.loads(RS_CALIBRATION.read_text())["gripper"]
        speed = round(RS_GRIPPER_MOTOR_SPEED / calibration["rad_per_m"], 6)  # m/s of one finger
        for joint in spec["robot"]["joints"]:
            if joint["name"] in arm["gripper_joints"]:
                joint["actuator"]["max_speed"] = speed

    rear = spec["cameras"]["rear"]
    rear["pos"] = [BASE_X - 0.20, 0.25, 1.4]
    # Camera frame (looks along -z, +y up) expressed in end_link: looks out of the gripper (+x), up is end_link +z.
    camera_in_end = np.column_stack([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    spec["cameras"]["wrist"] = {"parent": "end_link", "pos": [-0.10, 0.0, 0.06], "quat_wxyz": wxyz(camera_in_end),
                                "fovy_deg": 70.0, "resolution": [640, 480], "observation_key": "wrist_image (optional)"}
    if arm_key == "rs":
        spec["cameras"]["wrist"].update(parent="gripper_end", **RS_WRIST_CAMERA)
    out = ROOT / "assets" / "tasks" / arm["task"] / "task.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which not in ("dm", "rs", "all"):
        sys.exit("usage: python tools/build_b601_task.py [dm|rs|all]")
    for arm_key in ARMS:
        if which in (arm_key, "all"):
            build(arm_key)


if __name__ == "__main__":
    main()
