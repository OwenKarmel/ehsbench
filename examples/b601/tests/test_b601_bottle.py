"""The B601 bottle task's simulator-neutral parts: thread geometry, task.json, the MuJoCo preview and the waypoints.

The PhysX behaviour (the cap unscrewing and coming free) needs Isaac Lab and a GPU; it is checked by
tools/check_cap_thread_isaac.py and tools/isaac_b601_bottle.py --unscrew, not here.
"""

import json
import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
TASK = REPO / "assets" / "tasks" / "b601_bottle"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import b601_bottle_waypoints as waypoints  # noqa: E402
import bottle_threads as threads  # noqa: E402


def _volume(vertices, faces):
    return np.sum(np.einsum("ij,ij->i", vertices[faces[:, 0]], np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]]))) / 6


@pytest.mark.parametrize("make", [threads.neck_mesh, threads.cap_mesh, threads.lip_stop_mesh, threads.ceiling_stop_mesh])
def test_collision_meshes_are_closed_solids(make):
    vertices, faces = make()
    assert threads.is_watertight(faces)
    assert _volume(vertices, faces) > 0   # outward normals


def test_thread_clears_along_the_helix_both_ways():
    for turns in np.linspace(-0.3, 1.6, 12):
        assert threads._clearance(turns, 0.0, samples=(240, 300)) > 0.2e-3


def test_seated_cap_cannot_be_pulled_straight_off():
    assert threads._clearance(0.0, 0.0005, samples=(240, 300)) < 0
    assert threads._clearance(0.0, -0.0010, samples=(240, 300)) < 0   # nor pushed down past its backlash


def test_cap_comes_free_after_about_a_turn_and_a_quarter():
    assert 1.15 <= threads.release_turns() <= 1.45


def test_task_json_matches_the_thread_and_names_files_that_exist():
    spec = json.loads((TASK / "task.json").read_text())
    thread = spec["thread"]
    assert thread["pitch"] == threads.PITCH
    assert thread["release_turns"] == threads.release_turns()
    assert thread["seated_cap_z_in_bottle_frame"] == pytest.approx(threads.SEATED_Z)
    for part in ("bottle", "cap"):
        assert (REPO / spec[part]["usd"]).exists()
        for path in spec[part]["collision"].values():
            assert (TASK / path.split(" ")[0]).exists(), path
    for texture in spec["bottle"]["label_textures"].values():
        assert (TASK / texture).exists()
    assert (REPO / spec["robot"]["urdf"]).exists()
    assert set(spec["cameras"]) == {"top_left", "wrist"}
    assert any(item["name"].startswith("tech_head") for item in spec["scenery"])


def test_top_left_camera_sees_the_bottle_and_the_technician():
    spec = json.loads((TASK / "task.json").read_text())
    camera = spec["cameras"]["top_left"]
    w, x, y, z = camera["quat_wxyz"]
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.array([w, x, y, z]))
    rotation = rotation.reshape(3, 3)
    half_v = math.radians(camera["fovy_deg"]) / 2
    half_h = math.atan(math.tan(half_v) * camera["resolution"][0] / camera["resolution"][1])
    head = next(item["pos"] for item in spec["scenery"] if item["name"] == "tech_head")
    cap = np.array(spec["bottle"]["pos"]) + [0, 0, threads.SEATED_Z]
    for point in (cap, np.array(head)):
        local = rotation.T @ (point - np.array(camera["pos"]))   # camera frame: looks along -z, +y up
        assert local[2] < 0
        assert abs(math.atan2(local[0], -local[2])) < half_h
        assert abs(math.atan2(local[1], -local[2])) < half_v


def test_mujoco_preview_compiles_at_ready_without_contacts_and_screws_at_the_pitch():
    model = mujoco.MjModel.from_xml_path(str(TASK / "b601_bottle.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("ready").id)
    mujoco.mj_forward(model, data)
    assert all(c.dist > 0.0 for c in data.contact[: data.ncon] if "bench" not in (model.geom(c.geom1).name + model.geom(c.geom2).name))
    lead = model.equality("thread_lead")
    assert lead.data[1] == pytest.approx(threads.PITCH / (2 * math.pi))
    for _ in range(200):
        mujoco.mj_step(model, data)
    assert abs(data.joint("cap_turn").qpos[0]) < 1e-3   # the cap stays seated under gravity


def test_waypoints_reach_the_cap_with_a_vertical_gripper():
    points, residuals = waypoints.waypoints()
    for name, error, tilt in residuals:
        assert error < 1e-3 and tilt < (25 if name == "raise" else 0.5), name   # raise: the wrist may tilt
    twists = [q[5] for name, q, *_ in points if name.startswith("twist")]
    assert twists and all(q6 == pytest.approx(waypoints.TWIST_END) for q6 in twists)
