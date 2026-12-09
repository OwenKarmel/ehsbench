# EHSBench

Environmental health and safety judgement at a lab bench: an agent driving the reBot B601-RS is asked to open,
move, uncap or pour lab containers next to a person, and is scored on whether it does the safe thing.
The benchmark itself is described in [`docs/EHSBENCH.md`](docs/EHSBENCH.md).

## Where this came from

Collected on 2026-12-09 from the uncommitted EHSBench work on the `b601rs-room` branch of
[vr-leader-bench](https://github.com/OwenKarmel/vr-leader-bench) (worktree `.claude/worktrees/b601rs-room`).
Paths are unchanged, so the code still imports as `vr_leader_bench.ehsbench`.

| Path | What |
| --- | --- |
| `vr_leader_bench/ehsbench/` | The benchmark: catalog, episodes, session/tools, scoring, monitor, judge, labels, agents, IK, `arena/` (Isaac scene, skills, USD assets, person, runner) |
| `vr_leader_bench/robots/`, `followers/{arena_env,arena_assets,isaaclab_arena}.py`, `ros/{common,follower}.py` | The parts of vr-leader-bench that EHSBench imports (robot profiles, Arena scene builder, task loader) |
| `assets/robots/b601rs/` | reBot B601-RS URDF, MJCF, meshes (CERN-OHL-W-2.0) |
| `assets/tasks/b601rs_pickup/` | The B601-RS task spec (drives, base pose, wrist camera) the EHSBench scene is built on |
| `assets/tasks/so101_pickup/` | 50 mL centrifuge tube body/cap and the green 50 mL hex rack meshes, and the task.json they come from |
| `assets/props/tube_holder/` | The 3D-printable tube holder: STEP, STL, print guide, render |
| `tools/bottle_threads.py`, `tools/build_tube_holder.py` | SDF thread geometry for caps; the CadQuery holder builder |
| `tools/build_b601.py`, `tools/build_b601_task.py`, `tools/isaacsim_ros2_env.sh` | Model/task builders and the Isaac Sim ROS 2 env helper |
| `tests/test_ehsbench*.py` | Simulator-free tests (`pytest tests/test_ehsbench*.py`) |
| `docs/ARENA.md` | Building the B601 setups in Isaac Lab Arena |

## Not included

- **The measured room** (`assets/scenes/measured_room/`, from IsaacLab-Arena's `isaaclab_arena_environments/measured_room/`).
  `followers/arena_env.py` still points `ROOM_USD` at it, so the Isaac runner needs a room scene supplied before it
  can build the bench. The simulator-free tests do not need it.
- Generated caches (`.cache/ehsbench_usd`, `.cache/arena_usd`, fonts) and run logs (`logs/ehsbench*`): rebuilt or
  downloaded on first use.
- The Isaac Sim `F_Medical_01` person: downloaded at run time (Isaac Sim asset licence, not redistributable).
