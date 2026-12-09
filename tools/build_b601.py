#!/usr/bin/env python
"""Generate the reBot Arm B601 leaders drawn on the VR bench: B601-DM and B601-RS.

Both come from Seeed-Projects/reBot-DevArm, Rebot_Arm_description/ (CERN-OHL-W-2.0, LICENSE and
source.json kept beside each). The two arms share the same parallel gripper, and the end frame each
model puts on it is the same: origin at the fingertips, +x out of the gripper, the fingers sliding
along y. So both get the same two sites on that frame:

  - `pinch`  at x = -0.015, between the finger pads: the grasp point to use on the follower
  - `handle` at x = -0.085, inside the palm: where the operator holds the virtual leader

(The upstream `tcp` sites are dropped: DM's sits at the back of the palm, RS's at the fingertips.)

Every leader is visual only: collision geoms (contype 1), contact excludes, equality constraints and
actuators are dropped (the bench adds one kinematic actuator per driven joint itself).

dm  -> assets/robots/b601/b601_leader.xml, from mjcf/rebotarm_b601_colored.xml @ 2432f43.
       Also drops <option> and the grasp demo scene (lights, camera, floor, table, three objects, the
       ik_target mocap), keeping the base_link subtree. Fingers: finger_left 0..0.05 m, finger_right its
       mirror (-0.05..0); the bench drives finger_left (robots/b601.py).

rs  -> assets/robots/b601rs/b601rs_leader.xml, from mjcf/rs_arm.xml @ 6a1b736 (archived with only the
       default D405 wrist-camera variant, see source.json). Also drops the wrist camera geoms and the
       wrist_rgb camera (the leader is a handle, not a camera rig). Fingers: joint7 (a massless coupler,
       0..0.05 m) drives joint_left and joint_right 1:1 through equality constraints upstream; the bench
       drives joint7 and copies it to both fingers (robots/b601rs.py). Arm joint ranges are narrowed to
       the tighter of the upstream model's and MotorBridge Studio's B601-RS limits (RS_LIMITS below).

Each arm also gets a follower model for physics simulators (Isaac Lab Arena): the same arm with its collision
geoms and the finger contact exclude kept, and only the `pinch` site.

dm  -> assets/robots/b601/b601.xml.
rs  -> assets/robots/b601rs/b601rs.xml. Also drops the wrist_rgb camera (simulators add their own), the
       equality constraints and the torque motors: the follower drives joint7, joint_left and joint_right
       itself, all to the same target (robots/b601rs.py gripper_mimic), since a PhysX articulation has no
       joint equality. joint7's coupler body gets 10 g so PhysX can integrate it. Arm ranges as for the leader.

Run from the repo root:  python tools/build_b601.py [dm|rs|all]   (default: all)
"""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROBOTS = Path(__file__).resolve().parent.parent / "assets" / "robots"

PINCH_POS = "-0.015 0 0"
HANDLE_POS = "-0.085 0 0"
DM_SCENE_MATERIALS = ("floor_mat", "table_mat", "pick_zone_mat", "place_zone_mat", "object_red_mat",
                      "object_blue_mat", "object_yellow_mat", "target_mat", "tcp_mat")

# B601-RS arm joint limits (rad): the intersection of the upstream URDF/MJCF ranges and MotorBridge Studio's
# REBOT_ARM_ROBSTRIDE_JOINT_LIMITS (motorbridge-studio src/lib/robotArm.js). Studio's J3 upper limit (3.5)
# is past the model's 3.14, so the model wins there; everywhere else Studio is the tighter one.
#   joint   upstream model     Studio            used here
#   joint1  -2.80 .. 2.80      -2.53 .. 2.53     -2.53 .. 2.53
#   joint2  -0.20 .. 3.14 (*)   0.00 .. 2.96      0.00 .. 2.96
#   joint3  -0.20 .. 3.14 (*)   0.00 .. 3.50      0.00 .. 3.14
#   joint4  -1.57 .. 1.57      -1.39 .. 1.57     -1.39 .. 1.57
#   joint5  -1.57 .. 1.57      -1.57 .. 1.57     -1.57 .. 1.57
#   joint6  -3.14 .. 3.14      -1.57 .. 1.57     -1.57 .. 1.57
# (*) the MJCF says -0.2; the URDF says 0.
RS_LIMITS = {
    "joint1": (-2.53, 2.53),
    "joint2": (0.0, 2.96),
    "joint3": (0.0, 3.14),
    "joint4": (-1.39, 1.57),
    "joint5": (-1.57, 1.57),
    "joint6": (-1.57, 1.57),
}


def _strip_visual_only(root, end_body: str, extra_geom_filter=lambda geom: False, prune_assets=False):
    """Drop collisions, upstream tcp sites, contacts, equalities and actuators; add pinch and handle."""
    for tag in ("contact", "equality", "actuator"):
        for child in root.findall(tag):
            root.remove(child)
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "geom" and (child.get("contype") == "1" or extra_geom_filter(child)):
                parent.remove(child)
            elif child.tag == "site" and child.get("name") == "tcp":
                parent.remove(child)
    if prune_assets:  # meshes and materials no remaining geom uses (RS: collision pieces, wrist cameras)
        used_meshes = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
        used_materials = {g.get("material") for g in root.iter("geom") if g.get("material")}
        asset = root.find("asset")
        for child in list(asset):
            if child.tag == "mesh" and child.get("name") not in used_meshes:
                asset.remove(child)
            elif child.tag == "material" and child.get("name") not in used_materials:
                asset.remove(child)
    end = next(b for b in root.iter("body") if b.get("name") == end_body)
    ET.SubElement(end, "site", name="pinch", pos=PINCH_POS, size="0.004", group="4", rgba="1 0 1 1")
    ET.SubElement(end, "site", name="handle", pos=HANDLE_POS, size="0.004", group="4", rgba="0 1 1 1")


def _write(tree, out: Path):
    ET.indent(tree, "  ")
    out.write_text("<!-- Generated by tools/build_b601.py. Do not edit by hand. -->\n"
                   + ET.tostring(tree.getroot(), encoding="unicode") + "\n")
    print(f"wrote {out.relative_to(ROBOTS.parent.parent)}")


def build_dm():
    root_dir = ROBOTS / "b601"
    tree = ET.parse(root_dir / "mjcf" / "rebotarm_b601_colored.xml")
    root = tree.getroot()
    root.set("model", "b601_leader")
    root.find("compiler").set("meshdir", "meshes")
    root.remove(root.find("option"))
    asset = root.find("asset")
    for child in list(asset):
        if child.tag == "texture" or child.get("name") in DM_SCENE_MATERIALS:
            asset.remove(child)
        elif child.tag == "mesh" and "collision" in child.get("name", ""):
            asset.remove(child)
    worldbody = root.find("worldbody")
    for child in list(worldbody):
        if child.get("name") != "base_link":
            worldbody.remove(child)
    _strip_visual_only(root, "end_link")
    _write(tree, root_dir / "b601_leader.xml")


def _add_pinch(root, end_body: str):
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "site" and child.get("name") == "tcp":
                parent.remove(child)
    end = next(b for b in root.iter("body") if b.get("name") == end_body)
    ET.SubElement(end, "site", name="pinch", pos=PINCH_POS, size="0.004", group="4", rgba="1 0 1 1")


def build_dm_follower():
    root_dir = ROBOTS / "b601"
    tree = ET.parse(root_dir / "mjcf" / "rebotarm_b601_colored.xml")
    root = tree.getroot()
    root.set("model", "b601")
    root.find("compiler").set("meshdir", "meshes")
    root.remove(root.find("option"))
    asset = root.find("asset")
    for child in list(asset):
        if child.tag == "texture" or child.get("name") in DM_SCENE_MATERIALS:
            asset.remove(child)
    worldbody = root.find("worldbody")
    for child in list(worldbody):
        if child.get("name") != "base_link":
            worldbody.remove(child)
    _add_pinch(root, "end_link")
    _write(tree, root_dir / "b601.xml")


def build_rs_follower():
    root_dir = ROBOTS / "b601rs"
    tree = ET.parse(root_dir / "mjcf" / "rs_arm.xml")
    root = tree.getroot()
    root.set("model", "b601rs")
    root.find("compiler").set("meshdir", "meshes")
    for body in root.iter("body"):
        for camera in body.findall("camera"):
            body.remove(camera)
    for tag in ("equality", "actuator"):
        for child in root.findall(tag):
            root.remove(child)
    coupler = next(b for b in root.iter("body") if b.get("name") == "gripper_coupler")
    coupler.find("inertial").set("mass", "0.01")
    _add_pinch(root, "gripper_end")
    for joint in root.iter("joint"):
        if joint.get("name") in RS_LIMITS:
            low, high = RS_LIMITS[joint.get("name")]
            joint.set("range", f"{low:g} {high:g}")
    _write(tree, root_dir / "b601rs.xml")


def build_rs():
    root_dir = ROBOTS / "b601rs"
    tree = ET.parse(root_dir / "mjcf" / "rs_arm.xml")
    root = tree.getroot()
    root.set("model", "b601rs_leader")
    root.find("compiler").set("meshdir", "meshes")
    for body in root.iter("body"):
        for camera in body.findall("camera"):
            body.remove(camera)
    # Visual only: geoms default to colliding in MuJoCo, so say so once for any geom that does not set it.
    default = root.find("default")
    if default is None:
        default = ET.Element("default")
        root.insert(list(root).index(root.find("worldbody")), default)
    ET.SubElement(default, "geom", contype="0", conaffinity="0")
    _strip_visual_only(root, "gripper_end", extra_geom_filter=lambda g: (g.get("name") or "").startswith("wrist_"),
                       prune_assets=True)
    for joint in root.iter("joint"):
        if joint.get("name") in RS_LIMITS:
            low, high = RS_LIMITS[joint.get("name")]
            joint.set("range", f"{low:g} {high:g}")
    _write(tree, root_dir / "b601rs_leader.xml")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which not in ("dm", "rs", "all"):
        sys.exit("usage: python tools/build_b601.py [dm|rs|all]")
    if which in ("dm", "all"):
        build_dm()
        build_dm_follower()
    if which in ("rs", "all"):
        build_rs()
        build_rs_follower()


if __name__ == "__main__":
    main()
