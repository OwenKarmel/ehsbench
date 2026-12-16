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

## Running in Isaac Lab Arena

EHSBench is an [Isaac Lab Arena plugin](https://github.com/isaac-sim/IsaacLab-Arena/pull/1804): installing the
package registers its rig (`ehsbench_bimanual_b601rs`), scene assets (`ehsbench_measured_room`, `ehsbench_vessel`,
`ehsbench_cap`, `ehsbench_tube_rack`, ...) and task kind (`EHSBenchTask`) with Arena, through the
`isaaclab_arena.plugins` entry point in `pyproject.toml`. Each task is an environment YAML in `ehsbench/arena/tasks/`,
like RoboLab's DROID tasks, and Arena's runners build, reset, step and score it on their own.

```bash
# Once: Arena's image at a commit with plugin support, then EHSBench's image on top of it.
git clone https://github.com/isaac-sim/IsaacLab-Arena.git && cd IsaacLab-Arena && git submodule update --init
docker/build_docker.sh -n isaaclab_arena:main-c0538a1           # Arena's own build script
cd <ehsbench> && docker build -f docker/ehsbench.Dockerfile -t ehsbench-arena:latest .

gpucal list                                                       # the GPU is shared: check, then book
tools/arena.sh python isaaclab_arena/evaluation/policy_runner.py --policy_type zero_action \
    --num_episodes 1 --seed 3 --output_base_dir /work/ehsbench/logs/arena \
    --env_spec /work/ehsbench/ehsbench/arena/tasks/lift_tube.yaml
tools/arena.sh python -m ehsbench.arena.catalog --run --seeds 0 1 2 --out /work/ehsbench/logs/arena_eval
```

`tools/arena.sh` runs a command in `ehsbench-arena:latest` with this checkout mounted over the installed one. Rebuild
the image only when the entry points change. In an environment:

- **Action (14):** absolute joint targets, left arm then right: joint1..joint6 (rad), then the gripper (one finger's
  travel, m). The gripper slews at the motor's top speed. For the first 0.5 s of every episode the arms hold home,
  whatever the policy sends, while the objects settle.
- **Seeds:** episode `k` of a run with `--seed s` uses the layout of seed `s + k`, the same layout as
  `EHSBenchEnv.reset(seed=s + k)`.
- **Observations:** the `policy` group has both arms' joint positions. With `--enable_cameras`, the `camera_obs`
  group has the four C270 images (`top_camera_rgb`, `left_wrist_camera_rgb`, `right_wrist_camera_rgb`,
  `side_camera_rgb`), rendered every control step; `--record_camera_video` records them.
- **Results:** `episode_results_rank0.jsonl` has Arena's `success` (the task's success term) and an `ehsbench`
  field: the layout seed, the layout, and where the objects ended up.

Physics (240 Hz PhysX under 30 Hz control), the lights and the rig are in `ehsbench/arena/tasks/ehsbench_defaults.yaml`.
`EHSBenchEnv` (`ehsbench/arena/env.py`) builds the same YAML for code that wants `SceneState`s and images; the VR
follower uses it.

### Optional Isaac integrations

The default follower uses stock Isaac Lab and Pillow. Both optional packages are maintained separately
and currently require local checkouts. Install only the packages you need into the Arena environment.

```bash
python -m pip install -e ../isaac-camera-streams
python -m pip install -e ../isaac-sim-accelerator
python -m isaac_sim_accelerator.build --arch sm_120
```

The follower uses the shared JPEG encoder when installed. Camera selection and capture stay with EHSBench.
For acceleration, use the package's pinned Isaac Sim GPU plugin and select the build for your GPU
(`sm_120` or `sm_89`). Set `ISAACLAB_PATH` to the Isaac Lab checkout. Make sure its Python environment
can import EHSBench and the accelerator. After reserving the GPU, opt in for one process with either command.

```bash
EHSBENCH_PHYSX=accelerated tools/launch_vr.sh lift_tube right 0
python -m isaac_sim_accelerator --lab -m ehsbench.arena.run --task lift_tube --seeds 0
```

The launcher leaves installed Isaac Sim libraries unchanged. Omit `EHSBENCH_PHYSX` or set it to `stock`
for the original follower launch path.
