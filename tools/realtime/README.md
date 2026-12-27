# Real-time Isaac Sim control

This opt-in EHSBench mode runs one headless scene on the RTX 5060. Each 30 Hz command still advances Isaac Sim by eight 1/240 s physics steps with the original 192 position iterations and one velocity iteration. It serves the `EHSBenchEnv` state and joint-command API. Camera rendering, VR display, Gym training observations and per-tick training logs are outside this mode.

## Run on the Linux host

Check the shared GPU calendar and reserve a slot first. The host wrapper uses the local Arena image `isaaclab_arena:a72262a0f1`. The build downloads pinned PhysX sources and CUDA 12.8.1 compiler components. Its outputs live in `.cache/realtime`. Rebuild after changing the CUDA or C++ sources.

Run these commands from the repository root. Set the EULA variable only if you accept NVIDIA's terms.

```bash
tools/realtime/docker.sh --build
export OMNI_KIT_ACCEPT_EULA=YES
tools/realtime/docker.sh --pace --require-realtime
```

The default run exercises both arms and grippers for 300 control ticks. To run a complete manipulation task in the same mode, use the scripted lift.

```bash
tools/realtime/docker.sh --scripted --pace --require-realtime
```

The pacing loop sleeps when ahead and keeps every physics step when behind. The benchmark reports wall time after reset and settling, the measured physics clock advance, work per tick, and the number of ticks over 33.33 ms. With pacing, the real-time check fails if cumulative lag ever exceeds one control tick. Without pacing, it requires at least 1.0 simulated second per wall second. A full scripted run must also lift the tube successfully on tick 286.

On the Ryzen 7 5700X and RTX 5060, the 9.533 s lift took 79.691 s in stock Isaac Sim, **7.498 s unpaced** (1.27× real time) and **9.539 s paced**. These timings exclude tracing. Three paced ticks took over 33.33 ms, with a worst accumulated lag of 5.56 ms. This is a soft real-time mode. An expensive policy or other GPU users can consume that margin.

## Check physics against stock Isaac Sim

The 7 KB `lift_tube.npz` fixture holds only the 286 joint commands recorded during a successful seed 0 scripted lift. Both runs simulate the grasp from reset. The fixture contains no object trajectory, sensor values or expected result.

```bash
tools/realtime/docker.sh --baseline --scripted --physics-trace --save .cache/lift-240.npz
tools/realtime/docker.sh --reference .cache/lift-240.npz --require-realtime
tools/realtime/docker.sh --scripted --require-realtime
```

The first command runs the stock simulator in a fresh process. The second replays its inputs with acceleration and checks both speed and exact numeric equality. It compares all joint positions and speeds, all link and movable-object poses and velocities after every physics step, plus finger forces, success, termination and timeout at control rate. A discrepancy or unexpected step count fails the run. Omit `--physics-trace` on the baseline for a control-rate comparison. The third command measures speed without the extra readbacks.

The same comparison works with the default moving-arm commands. Pass the same `--task` and `--seed` on both sides. For example, use `--seed 3 --steps 120` on the baseline and `--seed 3` on the replay. The saved action count determines replay length.

These fresh-process comparisons on the RTX 5060 had zero differing samples and zero solver fallbacks.

| Task | Input | Seed | Physics steps |
| --- | --- | ---: | ---: |
| `lift_tube` | Successful scripted grasp and lift | 0 | 2,288 |
| `lift_tube` | Moving arms and grippers | 3 | 960 |
| `lift_bottle` | Moving arms and grippers | 7 | 360 |
| `pick_place_tube` | Moving arms and grippers | 7 | 360 |

## Use with an EHSBench policy

Inside the Arena environment, wrap the normal Python command with `tools/realtime/run.sh`. For a policy in `my_policy.py`, use the following command from the repository root.

```bash
tools/realtime/run.sh "$ISAACLAB_PATH/isaaclab.sh" -p my_policy.py
```

Construct `EHSBenchEnv("lift_tube", cameras=False)`, call `reset`, supply 14 absolute joint targets to `step`, and reset again on `result.done`. The caller controls pacing and policy computation time. Launching without the wrapper selects stock Isaac Sim.

The wrapper sets a process-local `LD_PRELOAD`. It leaves Isaac Sim's installation and libraries unchanged. Activation checks the loaded GPU PhysX plugin's SHA-256 digest and GPU architecture (`sm_120`). Unsupported configurations fail at startup. The CUDA code uses private layouts from this build. A plugin upgrade requires a new compatibility check and trajectory comparison.

The accelerator distributes triangle tests across GPU threads and preserves contact ordering. After each transform update, a separate CUDA stream computes mesh contact candidates from a snapshot. The live collision step checks the pair, transforms and geometry before using the candidates. A mismatch invokes the original collision routine.

The adapter checks the constraint layout before combining intermediate TGS position iterations. PhysX retains the first and last position iterations, velocity solve and final writeback. Unsupported layouts stay on stock kernels and can be slower. The reported `fused` and `fallback` counts expose this behavior.

When EHSBench launches Kit, the mode sets `/persistent/physics/numThreads=0` for the single GPU scene. If you supply an existing app, pass that setting at launch for comparable timing. Arena evaluates task progress once per control tick and handles episode boundaries. The fast path skips repeated writes of unchanged implicit actuator targets and unused training bookkeeping.

Validation applies to the tested trajectories and hardware. For new scenes or control inputs, repeat the stock comparison before relying on the results. See [the PhysX license](LICENSE-PhysX.txt) for the upstream code adapted here.
