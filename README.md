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

## Headless simulation at 30 Hz

See [real-time Isaac Sim control](tools/realtime/README.md) for the RTX 5060 launcher and the physics comparison against stock Isaac Sim.

## Teleoperating with vr-leader-bench

`ehsbench/vr_follower.py` makes EHSBench a [vr-leader-bench](https://github.com/OwenKarmel/vr-leader-bench)
follower: the Quest's leader (`--robot b601rs`) drives one arm (`--arm left|right`, the other holds home) over ROS 2,
the task's own success term ends the episode, and the top, wrist and side cameras show on the headset's panel.

```bash
python3 /usr/local/bin/gpu_check.py --hours 1                      # the GPU is shared
OMNI_KIT_ACCEPT_EULA=YES VRLB=<vr-leader-bench, ehsbench-link branch> ARENA=<IsaacLab-Arena> \
    tools/launch_vr.sh lift_tube right 0                           # task, arm, GPU
```

The script starts the follower (Arena's Python, pinned to the GPU, log in `logs/vr_follower.log`), then the leader,
and prints the address to open in the Quest browser. Accepting the Omniverse EULA is yours to do (the variable above).
Not yet run end to end: the scene has not been driven from a headset.

**Watching the scripted policy (spectator mode).** The bench's menu (on the page, and the MENU tab low on the left
in the headset) picks the task and the mode. *Watch demo* hands both arms to the scripted policy
(MrRobo's EHSBench oracle, `mrrobo.embodiments.ehsbench_oracle`, through `ehsbench/vr_oracle.py`; or the follower's
`--policy MODULE:FACTORY`), which plays episode after episode on
new layouts, and turns the headset into a spectator: it draws Isaac Sim's own scene in 3D and you fly freely through
it. The follower reads the stage once per task (`ehsbench/isaac_scene.py`: every visible mesh and shape, on the rigid
body that carries it) and sends it on `/follower/scene`, then each body's pose from the physics every step on
`/follower/scene_state`, so the room, table, arms and objects are exactly Isaac's. You fly through it (sticks to fly and turn, grips to grab, drag and scale the world; on a desktop, orbit and W A S D). *Teleoperate*
goes back to the leader. Picking another task rebuilds the scene in the running Isaac Sim (about 15 s). `MODE=demo tools/launch_vr.sh open_tube` starts in demo mode; it needs MrRobo (`MRROBO`, default
`~/MrRobo`) and a directory holding inspect-robots 1.0.0 (`INSPECT_ROBOTS`). Another policy is `make_policy(env)`
returning an object with `reset(state)`, `act(state)` (the 14 joint targets of `EHSBenchEnv.step`), `done` and
`phase`.
