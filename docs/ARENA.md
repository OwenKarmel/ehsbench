# Rebuilding the setup in Isaac Lab Arena

Goal: the same SO-101 pickup the bench was built on (AutoBio, MuJoCo), then the same with the reBot B601, running
in Isaac Lab Arena and driven by the unchanged VR leader over ROS 2.

```
Quest browser ── WebSocket ──> leader (any ROS 2 Python env) ── /leader/joint_states ──> Arena follower (Isaac Lab Python)
                   panel  <── /follower/{rear,wrist}/image_raw/compressed, /follower/joint_states, /teleop/status ──┘
```

The leader and the follower are separate processes. They can run on the same machine or on two machines.

## 0. Status of each piece

| Piece | State |
| --- | --- |
| Leader bench, both robots | tested here: unit tests, and ROS round trips with the echo and AutoBio followers (`pytest tests`). Headset use was tested only with an emulated Quest 3 (IWER), never a real headset. |
| `followers/echo.py` | tested here, both robots |
| `followers/autobio_mujoco.py` | tested here against the AutoBio SO-101 task |
| `assets/tasks/so101_pickup/task.json` | exported from the validated MuJoCo scene (50/50 expert seeds, all 25 slots) |
| `followers/isaaclab_arena.py` | runs on Isaac Sim 6.2 / Isaac Lab 3.0 / Arena 0.3: 14/14 scripted pickups over all rows, ROS round trip with the leader. Not yet driven from a real headset. |
| `assets/tasks/b601_pickup/task.json` | B601 in the same scene (`tools/build_b601_task.py`): base at x = −0.30, 39/40 scripted top-down pickups over 18 of the 25 slots (`tools/arena_scripted_pickup_b601.py`). Gains are tuned, not the real arm's. ROS round trip and headset not tried with the B601. |

## Quick start (Isaac Sim 6.2, Isaac Lab 3.0, Arena's native uv install)

Pin a GPU first (`CUDA_VISIBLE_DEVICES`; the follower also keeps Kit's renderer on that GPU). Two terminals,
both in this repo:

```bash
# 1. Arena follower (Arena's Python; vr_leader_bench from this checkout, ROS 2 from Isaac Sim's bundle)
source tools/isaacsim_ros2_env.sh <IsaacLab-Arena>
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD:$PYTHONPATH \
    <IsaacLab-Arena>/.venv/bin/python -m vr_leader_bench.followers.isaaclab_arena --no-record   # --gui to watch

# 2. Leader (the leader's venv, same ROS)
source tools/isaacsim_ros2_env.sh <IsaacLab-Arena>
.venv/bin/python -m vr_leader_bench.ros.leader --robot so101
```

The first start converts `so101.xml` and writes the rack and tube USD into `.cache/arena_usd/` (about a minute);
later starts take about 15 s. Checks that need no headset:

```bash
PYTHONPATH=$PWD <IsaacLab-Arena>/.venv/bin/python tools/arena_scripted_pickup.py --seeds 11 13 14 25 36 38 51 69
ARENA_PYTHON=<IsaacLab-Arena>/.venv/bin/python .venv/bin/python -m pytest tests -k arena   # leader <-> Arena over ROS
```

How the pieces map onto Arena: `followers/arena_env.py` composes an embodiment (absolute joint positions, drives
from task.json), a scene (table, rack, tube, ground, light) and a task (no terminations; jaw contact sensors and the
two cameras) and builds them with `ArenaEnvBuilder`. The sections below are the design notes it was built from.

### In the measured room (`--scene room`)

`--scene room`, on the follower or on `tools/arena_scripted_pickup.py`, replaces the table, ground and dome light with
the measured bedroom in `assets/scenes/measured_room/` (a 3.0 x 2.9 m room of boxes with a white 88 x 88 cm table
under the east window and a dresser). The room is moved under the task rather than the task into the room. The room's
table top (0.72 m) is raised to task.json's table top (0.824 m), the robot base sits 14 cm in from the table's west
edge, centred in y, and the arm faces the window. So task.json's poses, slots, cameras and success heights all apply
unchanged. A ceiling bulb and a dim dome light it.

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD:$PYTHONPATH \
    <IsaacLab-Arena>/.venv/bin/python -m vr_leader_bench.followers.isaaclab_arena --scene room --no-record --gui
PYTHONPATH=$PWD <IsaacLab-Arena>/.venv/bin/python tools/arena_scripted_pickup.py --scene room --frames /tmp/room
```

Scripted pickups in the room: SO-101 5/5 and B601-RS 5/5 (seeds 0 to 4 each). If you change the table in
`generate_measured_room_usd.py`, update `ROOM_TABLE_*` in `followers/arena_env.py` to match.

The reBot B601-RS in the room (the arm from PR #1, `b601rs_pickup`; see "Running the B601-RS" below):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD:$PYTHONPATH \
    <IsaacLab-Arena>/.venv/bin/python -m vr_leader_bench.followers.isaaclab_arena --robot b601rs --scene room --no-record
.venv/bin/python -m vr_leader_bench.ros.leader --robot b601rs        # second terminal, same ROS
```

## 1. Bring up the leader against the echo follower first

On the Arena machine, in a plain ROS 2 environment (system Jazzy or RoboStack, see the README):

```bash
pip install -e .
python -m vr_leader_bench.ros.leader --robot so101 --follower echo
```

Open the printed `https://<tailscale address>:8443/` in the Quest browser and move the leader. If that works, the
network, certificate and topics are sorted out, and only the follower remains.

## 2. rclpy inside Isaac Lab

The follower must import `rclpy` from **Isaac Lab's** Python (3.11 for Isaac Sim 4.5 and 5.x), which cannot load a
system Jazzy built for Python 3.12. Options, best first:

1. **Isaac Sim's bundled ROS 2 libraries.** Isaac Sim ships rclpy and the common message packages for its own Python
   inside its ROS 2 bridge extension. Following Isaac Sim's "ROS 2 installation" docs, export `ROS_DISTRO`,
   `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` and add the extension's `<distro>/lib` to `LD_LIBRARY_PATH` before launching
   `isaaclab.sh -p`. The leader can stay on a system Jazzy. `sensor_msgs` and `std_msgs` are wire-compatible
   between Humble and Jazzy over Fast DDS, but check with `ros2 topic echo` from each side.
2. **A Python 3.11 ROS 2 build** (RoboStack Humble, or Jazzy built from source) used by both processes.
3. **A relay**: leave Isaac without ROS and pass joint targets and images over a local socket to a separate ROS 2 node.
   `followers/isaaclab_arena.py` would then implement its `Backend` against the socket. This is more work, but it
   avoids every library clash.

Set the same `ROS_DOMAIN_ID` on both sides. Over Tailscale also set `ROS_STATIC_PEERS=<other machine>`, because DDS
multicast discovery does not cross it.

## 3. Build the SO-101 pickup environment

Everything is in `assets/tasks/so101_pickup/task.json`. The comments below name its keys.

- **Robot**: import `assets/robots/so101/so101.xml` with Isaac Lab's MJCF converter. It is the exact model the
  task was validated with. The alternative is TheRobotStudio's URDF (`tools/fetch_so101_urdf.sh`), whose link
  frames are the Menagerie model's.
  - Place the base at `robot.base`.
  - Joint drives: stiffness `kp`, damping `kv`, effort limit `force_range` and the joint limits, from
    `robot.joints[*].actuator`. The STS3215 values are kp 998.22, kv 2.731 and ±2.94 N·m. Also copy `damping`,
    `armature` and `frictionloss`.
  - Action: absolute joint positions for the 6 joints, in the wire order of `robots/so101.py`.
- **Table**: a fixed box, `table.top_box`, with its top at 0.824 m.
- **Rack**: a fixed rigid body at `rack.pos` / `rack.quat_wxyz`.
  - Collision: the 501 primitives in `rack.collision`, given in the rack frame. MuJoCo box sizes are half-extents.
  - Visual: `meshes/tube_rack_50ml_hex.obj`.
  - Slot centres: `rack.slots.positions`, 5×5 in the world frame, row 0 nearest the robot.
- **Tube**: one rigid object. Weld the cap to the body at `tube.cap_in_body_frame`, because MuJoCo's SDF thread has
  no Isaac equivalent.
  - Collision: `tube.body.collision` (33 primitives) and `tube.cap.collision` (65, the knurl). Keep the cap's
    knurl boxes: the SO-101's jaws grip them.
  - Visual meshes are in millimetres (`scale` 0.001), with the cap coloured lime green.
  - Mass is `tube.body.mass` + `tube.cap.mass`.
  - The body origin is the tube's bottom centre. At reset, put it on the chosen slot position.
- **Cameras**: `rear` in the world frame and `wrist` on the gripper link, 640×480. Use `fovy_deg`, and convert to a
  focal length for a pinhole camera. Poses use MuJoCo's camera frame (looking down −Z, +Y up), which is Isaac Lab's
  `convention="opengl"`.
- **Sensors**: contact sensors on the bodies named in `robot.jaw_bodies` (fixed jaw = `gripper`, moving jaw =
  `moving_jaw_so101_v1`), filtered to the tube.
- **Physics**: 500 Hz (`physics.timestep` 0.002) with decimation 10 (50 Hz control), and `num_envs = 1`.
- **Reset**: slot uniform over the 25 positions. Arm at `robot.ready` plus uniform `robot.ready_perturbation`.
  Gripper open (1.0).
- **Success** (`success`): the tube's bottom at least `lift_clearance` (1 cm) above the well rims (rack base +
  `rack_top_above_rack_base`), with both jaw bodies touching the tube. Check every 0.1 s, and it must hold for
  0.5 s. `ros/follower.py` already handles the interval and the settling, so the backend's `check()` evaluates only
  the rule (`ArenaBackend.check`).

This is what `followers/arena_env.py` and `followers/arena_assets.py` implement; see the quick start for how to run it.

**Matching MuJoCo.** Isaac's contact model differs from MuJoCo's. If grasps slip, tune friction (the jaws use
MuJoCo's default of 1.0, the cap knurl 1.0) and the drive gains before changing the geometry. The MuJoCo reference
still runs (step 6), so you can compare it side by side with the same seeds.

## 4. Recording

The backend writes `trajectory.npz` (joints, targets, dt) and `teleop.json` per episode. AutoBio records full sim
states instead. If the demos are for training, record what your policy pipeline expects (LeRobot dataset, Isaac Lab
HDF5 recorder) inside `begin_recording` / `end_recording`.

## 5. The B601 version

- **Robot**: `assets/robots/b601/urdf/ReBot_Arm_DM.urdf`, or the MJCF in `assets/robots/b601/mjcf/`. Note the
  following.
  - The fingers are two prismatic joints, and `finger_right` mimics `finger_left` × −1. Drive both, or add the mimic
    in Isaac. `ArenaBackend` writes both, and the embodiment drives both fingers.
  - The upstream MJCF's `tcp` site is at the back of the palm, not between the fingers. Use the `pinch` site that
    `tools/build_b601.py` adds (`end_link`, x = −0.015), or the same offset in the URDF. In `end_link`, +x points out
    of the gripper.
  - There are no motor gains in the source files. Damiao DM4340P on joints 1–3 and DM4310 on joints 4–6 and the
    gripper (27 N·m and 7 N·m peak in the URDF). Pick drive stiffness and damping to match what the real arm's
    position mode does.
- **Scene**: the B601 reaches 767 mm and its ready pose puts the finger pads 0.30 m in front of the base, 0.12 m
  above it. The SO-101's base at (−0.25, 0, 0.824) and the rack at x = 0.005 are probably too close: the rack's near
  row would be about 0.19 m from the base. An IK sweep with the gripper straight down showed −0.40 is too far (20 of 25 slots)
  and −0.30 reaches all 25 with the most joint-limit margin, so `b601_pickup` puts the base at x = −0.30.
- **Gripper**: the 100 mm parallel gripper takes the 35 mm cap from directly above or the 28 mm body from the side.
  Unlike the SO-101, it does not need the 50° tilt.
- **Leader**: `python -m vr_leader_bench.ros.leader --robot b601`. It publishes `joint1`..`joint6` and `gripper`
  (metres, 0 to 0.05).
- **B601-RS**: use `assets/robots/b601rs/urdf/ReBot_Arm_RS.urdf` (or `mjcf/rs_arm.xml`) and `--robot b601rs`. Same names
  and gripper units, but the joint axes are reversed against the DM's, the links differ, and the gripper is `joint7`
  with `joint_left` and `joint_right` following it 1:1 (equality constraints in the MJCF; the URDF's `gripper_joint1`/
  `gripper_joint2`). The `pinch` site sits at the same place (`gripper_end`, x = −0.015). RobStride motors; the URDF's
  effort limits are 36 N·m on joints 1–3 and 14 N·m on joints 4–6. Pick drive gains to match MotorBridge's pos_vel mode.

### Running the B601

```bash
python tools/build_b601.py && python tools/build_b601_task.py      # only to regenerate b601.xml and b601_pickup/task.json
source tools/isaacsim_ros2_env.sh <IsaacLab-Arena>
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=$PWD:$PYTHONPATH \
    <IsaacLab-Arena>/.venv/bin/python -m vr_leader_bench.followers.isaaclab_arena --robot b601 --no-record
.venv/bin/python -m vr_leader_bench.ros.leader --robot b601        # second terminal, same ROS
PYTHONPATH=$PWD <IsaacLab-Arena>/.venv/bin/python tools/arena_scripted_pickup_b601.py --seeds 0 1 2 3
```

Scripted result: 39/40 over seeds 0-39 (18 distinct slots); the miss held the tube with both fingers but did not
lift it clear. The approach point is only 4 cm above the grasp, because higher ones leave the joint limits in the far rows.

### Running the B601-RS

`--robot b601rs` runs the RS in Arena on `assets/tasks/b601rs_pickup/task.json`, with the follower model
`assets/robots/b601rs/b601rs.xml` (both generated: `python tools/build_b601.py rs && python tools/build_b601_task.py rs`).

- **Model**: `rs_arm.xml` with its collisions and the finger contact exclude, and the arm ranges the leader uses
  (`RS_LIMITS`, the tighter of the URDF's and MotorBridge Studio's). PhysX has no joint equality, so the MJCF's
  equalities and torque motors are dropped. `joint7` (its coupler given 10 g) and both fingers are each driven to
  the `gripper` value (`robots/b601rs.py` `gripper_mimic`).
- **Drives**: the DM's gains, with the RS URDF's effort limits (36 N·m on joints 1–3, 14 N·m on joints 4–6). These are
  guesses, not matched to MotorBridge's pos_vel mode. Same 400 Hz physics as the DM.
- **Gripper**: moves at the real gripper's speed and squeezes gently. The follower moves the gripper target toward the
  command at about 8.3 mm/s per finger (`max_speed` in task.json). That is MotorBridge's 1.0 rad/s at the motor,
  through the calibrated 119.78 rad/m, so a full stroke takes 6 s, as on the arm. Each finger pushes with at most
  5 N (the URDF's 8 N snapped shut). Don't cap the joint velocity in PhysX instead: the solver then brakes the
  fingers against the cap, the jaws read about 0.3 N and the tube slips (2/4 pickups).
- **Base**: at x = -0.30, as for the DM.
- **Wrist camera**: the real arm's D405 (the RS MJCF's `wrist_rgb` pose on `gripper_end`, 62.8° vertical FOV).
- **Grasp**: the scripted grasp tilts the gripper 20° from vertical. The RS's joint4 stops at -1.39 rad, MotorBridge's
  limit. With that stop, a vertical gripper can't be held more than about 2 cm above the cap anywhere on the rack. A
  20° tilt reaches every slot from the grasp point to 8 cm above it. Teleoperating, expect the same: the wrist can't
  point straight down while it is raised.

```bash
PYTHONPATH=$PWD <IsaacLab-Arena>/.venv/bin/python tools/arena_scripted_pickup_b601.py --robot b601rs --seeds 0 1 2 3 4 [--scene room]
```

Scripted result (room, slow gentle gripper): 9/10, seeds 0 to 9. The miss is slot (2, 4), which also failed twice in
40 with the old fast gripper (36/40). Not yet run from the headset or through the ROS round trip.

## 6. The MuJoCo reference

With AutoBio on the same machine (the YAM fork, branch `so101-vr`, in an env with its dependencies):

```bash
python -m vr_leader_bench.ros.leader --robot so101 --follower autobio --autobio ~/AutoBio-YAM/autobio --no-record
```
