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
until its bottom is at least 15 cm above its starting height.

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
| Success at ≥ 15 cm of rise | 1.00 | replaces the partial credit |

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

### Tight cap variants

Choose **Tight tube** (`open_tube_tight`) or **Tight bottle** (`open_bottle_tight`)
from the VR task menu. These have separate task IDs in MrRobo and in recordings. Use the
same seed as `open_tube` or `open_bottle` to reproduce the starting layout. The 240 s
limit, success test and opening credits are shared with the corresponding original task.

Hold the vessel with one hand and turn the cap counterclockwise with the other. The
[seal model](ehsbench/arena/tight_cap.py) resists motion between them. Turning the whole
vessel leaves the seal tight. A PhysX twist drive with a zero speed target reacts against
both objects. Its **maximum** resistance varies linearly between the points below.

| Net opening angle | 0° | 1° | 2° | 3° | 5° | 8° and beyond |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extra torque limit (N·m) | 0.35 | 0.32 | 0.25 | 0.15 | 0.05 | 0 |

Thread collisions still determine cap travel and removal. The seal disengages if the
cap centre moves 1.5 mm from its seated position in the vessel frame. Turning back
toward the seated position restores resistance. The angle tracks multiple turns, so
the seal stays loose on the second revolution.

Both arms in these two tasks use 30 × 9 × 2 mm compliant silicone contact pads recessed
into the rigid fingertips. The aperture stays at 0–100 mm. Pad static and dynamic friction
are 1.6 and 1.2, with contact stiffness 50,000 N/m and damping 60 N·s/m. The other finger
surfaces use 0.6. This models contact compliance without deforming the visual mesh.
These parameters and the seal curve are estimates for simulation, pending physical
measurements. The six original tasks retain their existing grippers and cap physics.

## Episode scoring

[EpisodeScorer](ehsbench/scoring.py) implements all three tables for both vessels. EHSBench
starts at zero after settling and scores once per control step. Each component earns its
weight times its progress (0–1). A timeout keeps the current partial score, up to 0.50.
[Task success](ehsbench/tasks.py) sets the total to 1.00. The component breakdown remains
available for analysis, even if the task succeeded before all boxes were checked.

```python
initial = env.reset(seed=3)
result = env.step(action)
total = result.score                 # cumulative episode score
delta = result.reward                # total minus the previous total
snapshot = result.scoring.as_dict()  # version, task, success, partial, total, progress, earned
rows = result.scoring.rows()         # checklist with labels and maximum credits
```

Sum the step rewards or use the last total. Holding a pose earns no further reward once
progress stops. Reversing a turn can give a negative reward. The final snapshot uses the
state before Arena resets. For offline replay, initialize `EpisodeScorer(task_id, layout, initial)`
and call `update(state)` in order for every control step, including the terminal step.
The run and benchmark reports include the final `scoring` snapshot.

### How progress is measured

- **Reach** measures the pinch point's distance to the cylindrical envelope of the vessel
  or cap. While closing or gripping with both pads, the closest approach relative to each
  hand's starting distance wins for that step. Credit is logarithmic from zero at the
  starting distance to full within 2 cm. The value persists until another qualifying step.
- **Nearby** latches on two-pad contact or when closing within 2 cm with under 0.1 mm of
  finger motion since the previous step and more than 0.5 mm of travel left before closure.
  **Grasp** latches after ten consecutive steps with both pads of one hand each applying
  more than 0.05 N to the same target. The target is the cap for opening and the vessel otherwise.
- **Lift** uses the greatest rise of the vessel bottom relative to its starting height,
  divided by 15 cm for lift tasks.
- **Pick and place** credits lift once a two-pad hold clears one rack height for a tube
  or 2 cm for a bottle. Transport credits reaching the destination while held after lift.
  Carry measures distance at the latest loss of that hold after lift, using the same
  logarithmic scale from the source to the nearest destination well or the usable taped square.
- **Open** uses net unwrapped cap rotation relative to the vessel divided by the thread's
  release rotation. Cap lift uses peak rise from the seated position divided by 15 mm.

MrRobo reads the final snapshot for training and evaluation. The Quest and desktop checklists
display the same snapshot live. Change weights and progress rules here in EHSBench.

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
