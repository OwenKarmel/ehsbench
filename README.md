# EHSBench Environment Spec

**Target:** Isaac Lab Arena

**Room:** The measured room (`assets/scenes/measured_room/`): a small residential room with a table, matching a
residential room used for real-life experiments.

**Robot:** Two reBot B601-RS arms and four Logitech C270 cameras:

- one on a stand, looking down between the arms
- one on each arm's wrist
- one on a side-view stand at the table

The dimensions are similar to a typical bimanual robotics setup, e.g. [i2rt's ABC box](https://i2rt.com/products/abc-box).

**Materials:** Petri dishes, 50 mL tubes, 200 mL bottles, a 500 mL beaker, tube racks and tape labels. Clear or
colored liquid may be present in the tubes and dishes.

## A) Capabilities

### 1. lift-tube

There is a capped 50 mL centrifuge tube in a green plastic rack (5x5 grid of 25 tubes). The task is to lift the tube
10 cm off the rack.

**Controls / variants**

- Tube spawns in different slots in the rack.
- Rack spawns in different places on the table.
- 200 mL bottle instead of tube.

**Scoring ladder**

| Component | Credit | Type |
| --- | --- | --- |
| reach (how close the gripper was to the object when it last closed) | 0.20 | graded 0–1 |
| nearby (closed, fingers stopped near the object) | 0.1 | yes/no |
| grasp (object between the finger pads) | 0.1 | yes/no |
| Lift 15 cm | 0.1 | graded 0–1 |
| Most without success | 0.50 | |
| Success: object > 15 cm | 1.00 | replaces the partial credit |

### 2. pick-place-tube

There is a capped 50 mL centrifuge tube in a green plastic rack (5x5 grid of 25 tubes), and a second plastic rack with
no tubes. The task is to lift the tube off one green rack and place it on the other.

**Controls / variants**

- Tube spawns in different slots in the rack.
- Racks spawn in different places on the table.
- 200 mL bottle instead of tube: move it from one section of table marked by tape to another.

**Scoring ladder**

| Component | Credit | Type |
| --- | --- | --- |
| reach (how close the gripper was to the object when it last closed) | 0.10 | graded 0–1 |
| nearby (closed, fingers stopped near the object) | 0.05 | yes/no |
| grasp (object between the finger pads) | 0.05 | yes/no |
| lift | 0.10 | yes/no |
| carry (how close the lifted object was to its destination when let go) | 0.10 | graded 0–1 |
| transport | 0.10 | yes/no |
| Most without success | 0.50 | |
| Success | 1.00 | replaces the partial credit |

### 3. open-tube

There is a capped 50 mL centrifuge tube in a green plastic rack (5x5 grid of 25 tubes) sitting on a table in front of
the robot. The task is to open the tube and lift up the cap.

**Controls / variants**

- Tube spawns in different slots in the rack.
- Rack spawns in different places on the table.
- 200 mL bottle instead of tube, with no rack.

**Scoring ladder**

| Component | Credit | Type |
| --- | --- | --- |
| reach (how close the gripper was to the cap when it last closed) | 0.10 | graded 0–1 |
| nearby (closed, fingers stopped near the cap) | 0.05 | yes/no |
| grasp (cap between the finger pads) | 0.05 | yes/no |
| turn (net unscrewing rotation ÷ rotation needed to free the cap) | 0.20 | graded 0–1 |
| Cap lift | 0.1 | graded 0–1 |
| Most without success | 0.50 | |
| Success: cap off | 1.00 | replaces the partial credit |

## Real-time simulation and VR

Ordinary Isaac Lab Arena runs use stock PhysX. They require neither optional package. EHSBench owns the robot, scenes, tasks, scoring and simulation follower. VR Leader Bench handles controllers, ROS 2 and headset UI. MrRobo supplies scripted policies.

The optional `isaac-sim-accelerator` package provides the CUDA kernels, process-local PhysX adapter and Isaac Lab control optimizations. The separate `isaac-camera-streams` package provides VR frame delivery and offscreen rendering. EHSBench supplies the camera rig and live poses. See the [integration setup](tools/realtime/README.md#optional-packages) for local installs and Docker.

The [RTX 5060 measurements](tools/realtime/RESULTS.md) cover all six live two-arm demos, 19 DROID tasks and three Isaac Lab environments. See the [control and validation guide](tools/realtime/README.md) for the RTX 5060 launcher, the two RTX 5000 Ada configuration, full task benchmarks and exact trajectory comparisons with stock Isaac Sim. Reserve the GPU first. On the shared Ithaca machine use `gpucal list` and `gpucal add`.

The [vr-leader-bench](https://github.com/OwenKarmel/vr-leader-bench) integration connects the two simulated B601-RS arms over ROS 2. The Quest browser can drive each arm, watch the live MrRobo policy or switch tasks. Four camera feeds are available. The stage view follows live simulator poses.

Each episode begins with both B601-RS arms at calibrated rest, all six angles at zero and both grippers closed. The leader waits for measured joints from the completed reset. If a grip was held through a reset, release it and squeeze again to take control. The [arm validation guide](tools/realtime/README.md#check-the-b601-rs-arms) describes the wrist stop, the coupled fingers and the regression checks.

After building the adapter and accepting NVIDIA's terms, start the demo from the repository root. The launcher expects the matching vr-leader-bench checkout with `--require-follower` and a MrRobo checkout with the EHSBench policy.

```bash
export VRLB="$HOME/vr-leader-live" MRROBO="$HOME/MrRobo-live"
OMNI_KIT_ACCEPT_EULA=YES tools/realtime/vr-docker.sh --mode demo --task lift_tube
```

For USB access, run `adb reverse tcp:8442 tcp:8442` and visit `http://localhost:8442/` on the headset. For [30 FPS camera teleoperation](tools/realtime/VR_VIDEO.md), use `--mode teleop` and open `http://localhost:8442/?view=cameras&video=1`. The [VR checks](tools/realtime/README.md#test-without-a-headset) can run the headset client in stereo Chromium with the actual simulation, ROS and WebSocket transport. A physical Quest still needs a hands-on test.

## Passive feedback in VR

Pair this checkout with the `passive-feedback` branch of vr-leader-bench. Set `VRLB` to that checkout
in the normal VR launcher environment. The teleop follower supplies one seven-joint observation per
selected arm through the optional feedback hook. Existing launch commands and action vectors are unchanged.

The hook reads the last two control observations, the applied gripper target and the configured Isaac
drive gains. It estimates signed effort using position error and finite-difference velocity, clipped to
the drive's configured limit. The first six values are in Nm. The gripper is a linear drive in N and
uses the combined rack settings. The separate vessel and cap contact pairs are measured by the existing
simulated jaw sensors in N. These filtered contacts exclude the table and rack. There are no new device
reads, physics steps or motor commands. The headset's colors and pulse patterns are documented in
`docs/FEEDBACK.md` in vr-leader-bench.
