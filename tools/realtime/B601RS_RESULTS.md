# B601-RS live demo changes

The original setup disabled contacts within each arm. With the calibrated shoulder geometry the green wrist cover now contacts its own shoulder. The two finger racks now follow a single motor through hard PhysX mimic constraints, following [Seeed's B601-RS model](https://github.com/Seeed-Studio/wiki-documents/blob/docusaurus-version/sites/en/docs/Robotics/Robot_Kits/reBot_Arm/B601_RS/reBot_Arm_B601_RS_isaacsim.md). The drive force limit is an estimate. Both arms start at zero with closed grippers. The VR leader waits for the measured reset and discards old clutch anchors.

## Checks on December 16, 2026 ET

On the RTX 5060, the two-arm press and release trace matched stock Isaac Sim over 2,800 physics steps including forces. The visible meshes stayed at least 0.49 mm apart. During the bottle lift the largest measured jaw midpoint displacement was 0.00077 mm, down from 19.24 mm in the previous run.

Each seed 0 run used four camera views, 240 Hz physics and 30 Hz control without pacing. Ratios measure wall time during the episode and exclude startup. These are simulator measurements. Headset delivery also depends on the connection.

| Successful task | Simulation speed |
| --- | ---: |
| Lift tube | 1.094× |
| Lift bottle | 1.101× |
| Pick and place tube | 1.021× |
| Pick and place bottle | 1.040× |
| Open bottle | 0.974× |
| Open tube | 0.954× |

A subsequent MrRobo reachability check fixed the missed tube lift at seed 21 in CPU simulation. A GPU repeat of that seed was interrupted to restore the demo. The [validation guide](README.md#check-the-b601-rs-arms) includes replay instructions.

## Files changed by checkout

### ehsbench-live

Robot geometry, solver, reset pose, VR integration, fixtures and checks

- `README.md`
- `assets/tasks/b601rs_pickup/task.json`
- `ehsbench/arena/b601rs.py`
- `ehsbench/arena/benchmark.py`
- `ehsbench/arena/embodiment.py`
- `ehsbench/arena/env.py`
- `ehsbench/arena/robot_assets.py`
- `ehsbench/rig.py`
- `ehsbench/robot.py`
- `ehsbench/vr_follower.py`
- `ehsbench/vr_oracle.py`
- `tests/test_b601rs.py`
- `tests/test_camera_delivery.py`
- `tests/test_realtime.py`
- `tests/test_vr_spectator.py`
- `tests/test_vr_visual.py`
- `tools/launch_vr.sh`
- `tools/realtime/B601RS_RESULTS.md`
- `tools/realtime/README.md`
- `tools/realtime/RESULTS.md`
- `tools/realtime/VR_CAMERA_RESULTS.md`
- `tools/realtime/VR_VIDEO.md`
- `tools/realtime/check_b601rs.py`
- `tools/realtime/check_vr.py`
- `tools/realtime/lift_tube.npz`
- `tools/realtime/vr-container.sh`
- `tools/realtime/vr-docker.sh`
- `tools/realtime/vr_lift.py`
- `tools/realtime/vr_visual.js`

### isaac-sim-accelerator

The updated solver, arm and island headers and tree test now live in `isaac_sim_accelerator/native/` and its `tests/` directory.

### vr-leader-live

ROS feedback, clutch reset and stale command handling

- `README.md`
- `docs/ROS_CONTRACT.md`
- `tests/test_leader.py`
- `tests/test_leader_rig.py`
- `vr_leader_bench/ros/follower.py`
- `vr_leader_bench/ros/leader.py`

### MrRobo-live

Grasp reachability near the wrist stop

- `mrrobo/embodiments/ehsbench_plan.py`
- `tests/test_ehsbench_oracle.py`
