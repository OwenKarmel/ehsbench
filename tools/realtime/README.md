# Isaac Lab GPU acceleration

The shared launcher supports Isaac Lab scripts that create their app with `AppLauncher`. In the pinned Arena runtime use `tools/realtime/run.sh --lab my_script.py` or `tools/realtime/run.sh --lab -m package.module`. It sets CPU physics worker count to zero unless explicitly set, installs the process-local GPU adapter on the first simulation step and reports kernel counts on close. It leaves native controls, camera cadence and episode handling in place.

## Solver paths and validation

The fused solver reads the iteration count, joint offsets, fixed links and parent links from PhysX. It can fuse a single partition with up to two floating articulations shaped as serial chains with optional terminal branches, limited single-axis joints and up to 14 links per articulation. For batched rigid-arm contacts, it checks remapped velocity slots and per-arm slab order before solving. Up to 20 contact entries can be processed across the two arms. Repeated slots, conflicting slab updates or other unsupported layouts select the ordinary solver or graph path.

For articulated scenes with other constraint layouts, the adapter can submit each repeated TGS position iteration as a CUDA graph. It learns the iteration boundary from the original kernel stream. Partition solves and the articulation updates between them stay in order. After the final partition, two recognized kernel sequences allow rigid body and articulation updates to run concurrently. Both branches finish before the next iteration. Other recognized sequences run serially. PhysX still supplies all kernel parameters, friction settings, timestep values and partition indices. The graph contains no simulation results. Contact layouts can change at every step.

The cache holds up to 512 entries per solver thread. A new combination of kernel functions, launch dimensions, shared memory sizes and argument bytes runs directly first. Reuse requires an exact match. Unrecognized launches or iterations over 64 calls flush any queued prefix in order and continue with ordinary launches. The velocity solve and writeback always use the original path.

| Counter | Meaning |
| --- | --- |
| `fused` | Steps using the fused single-partition kernel |
| `graph_steps` | Steps with at least one graph submission |
| `graph_iterations` | Position iterations submitted as graphs |
| `multi_partition_iterations` | Graph iterations containing multiple partition solves |
| `stock` | Steps without either optimization, including cache warmup |
| `last_fallback` | Last reason, including 64 for a sequence mismatch and 512 for a cold graph cache |

To test partition ordering, changing parameters and fallback on an unexpected kernel, run the following commands inside the Arena container with the CUDA toolkit used by the build. Reserve the GPU before testing.

```bash
g++ -std=c++17 -I.cache/realtime-build/cuda-12.8.1/include tests/partition_graphs.cpp -ldl -l:libcuda.so.1 -o /tmp/test-partitions
tools/realtime/run.sh /tmp/test-partitions
```

### Measured coverage

On the RTX 5060, the two-camera seed 0 DROID `banana_in_bowl` oracle succeeded in both fresh processes. Joint positions and speeds, link transforms and velocities, and the banana and bowl transforms and velocities matched exactly at every one of 1,152 physics steps. The adapter submitted graphs on 1,098 of those steps. Of 34,038 graph iterations, 16,957 contained multiple partition solves. The remaining 54 steps used ordinary launches. These counts exclude reset.

The traced 9.6 s episode took 22.62 s in stock Isaac Sim and 22.81 s with graphs. Both runs were about 0.42× real time. In a separate instrumented episode, four of every eight physics steps used each path. CUDA events from solver velocity initialization to the start of constraint conclusion averaged 6.31 ms for stock and 5.42 ms for the graph path (576 samples each). The 14% reduction in this portion of the solve did not translate to an end-to-end speedup in the traced comparison. The headless EHSBench lift still used the fused kernel for all 2,288 steps and matched its stock trace exactly.

## VR follower

Use `REALTIME=1 tools/launch_vr.sh lift_tube right 0` with the existing VR dependencies. The default three cameras can be selected explicitly with `CAMERAS="top right_wrist side"`. Use `CAMERAS=""` only when an external viewer supplies the visuals. In a local backend replay of the lift with JPEG encoding, the three cameras at 8 Hz achieved 0.70–0.72×, versus 1.14× without cameras. This excludes ROS transport and headset display.

## EHSBench control

This opt-in EHSBench mode runs one headless scene on the RTX 5060. Each 30 Hz command still advances Isaac Sim by eight 1/240 s physics steps with the original 192 position iterations and one velocity iteration. It serves the `EHSBenchEnv` state and joint-command API. The headless benchmark excludes rendering, training observations and training logs.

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

The generalized build matched the stock lift over 2,288 physics steps and ran at 1.055× including state capture on the Ryzen 7 5700X and RTX 5060. Individual ticks can exceed budget.

### Selecting a GPU and checking the runtime

The default build targets the local RTX 5060 (`sm_120`). For an RTX 5000 Ada (`sm_89`) with the same Arena image, use a separate cache and select the physics GPU by PCI order. The host cache holds the compiler, generated USDs, binaries and local results. Docker image layers and Kit's internal caches also need space on their respective filesystems.

```bash
export EHSBENCH_HOST_CACHE=/data/$USER/ehsbench-cache
export CUDA_VISIBLE_DEVICES=0
tools/realtime/docker.sh --build --arch sm_89
tools/realtime/docker.sh --preflight
```

The preflight checks the plugin hash, makes a PyTorch CUDA launch, verifies shared memory and warp size and loads the compiled CUDA modules. It requires a GPU reservation. The compiler targets CUDA 12.8, while PyTorch in this Arena image uses CUDA 13.0. [NVIDIA's CUDA compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) lists driver branch 580 as the minimum for ordinary CUDA 13.x minor version compatibility. Check compatibility with the entire image before using a host running driver 570. A cross-build alone cannot certify numerical equivalence on Ada. Run the stock and accelerated checks below on each target. An unverified PhysX GPU plugin will fail closed. The `--baseline` option runs without the adapter.

## Check physics against stock Isaac Sim

The 7 KB `lift_tube.npz` fixture holds only the 286 joint commands recorded during a successful seed 0 scripted lift. Both runs simulate the grasp from reset. The fixture contains no object trajectory, sensor values or expected result.

```bash
tools/realtime/docker.sh --baseline --scripted --physics-trace --save .cache/lift-240.npz
tools/realtime/docker.sh --reference .cache/lift-240.npz --require-realtime
tools/realtime/docker.sh --scripted --require-realtime
```

The first command runs the stock simulator in a fresh process. New traces include the task and seed. Replay uses those defaults and rejects conflicting options. Supply the original task and seed explicitly for older traces. The second replays its inputs with acceleration and checks both speed and exact numeric equality. It compares all joint positions and speeds, all link and movable-object poses and velocities after every physics step, plus finger forces, success, termination and timeout at control rate. A discrepancy or unexpected step count fails the run. Omit `--physics-trace` on the baseline for a control-rate comparison. The third command measures speed without the extra readbacks.

The same comparison works with the default moving-arm commands. Pass the same `--task` and `--seed` on both sides. For example, use `--seed 3 --steps 120` on the baseline and `--seed 3` on the replay. The saved action count determines replay length.

## Use with an EHSBench policy

Inside the Arena environment, wrap the normal Python command with `tools/realtime/run.sh`. For a policy in `my_policy.py`, use the following command from the repository root.

```bash
tools/realtime/run.sh "$ISAACLAB_PATH/isaaclab.sh" -p my_policy.py
```

Construct `EHSBenchEnv("lift_tube", cameras=False)`, call `reset`, supply 14 absolute joint targets to `step`, and reset again on `result.done`. The caller controls pacing and policy computation time. Launching without the wrapper selects stock Isaac Sim.

The wrapper sets a process-local `LD_PRELOAD`. It leaves Isaac Sim's installation and libraries unchanged. Activation checks the loaded GPU PhysX plugin's SHA-256 digest and GPU architecture (`sm_120` or `sm_89`). Unsupported configurations fail at startup. The CUDA code uses private layouts from this build. A plugin upgrade requires a new compatibility check and trajectory comparison.

The accelerator distributes triangle tests across GPU threads and preserves contact ordering. After each transform update, a separate CUDA stream computes mesh contact candidates from a snapshot. The live collision step checks the pair, transforms and geometry before using the candidates. A mismatch invokes the original collision routine.

The adapter checks the constraint layout before combining intermediate TGS position iterations. PhysX retains the first and last position iterations, velocity solve and final writeback. See the solver counters above for the path used on each workload.

When EHSBench launches Kit, the mode sets `/persistent/physics/numThreads=0` for the single GPU scene. If you supply an existing app, pass that setting at launch for comparable timing. Arena evaluates task progress once per control tick and handles episode boundaries. The fast path skips repeated writes of unchanged implicit actuator targets and unused training bookkeeping.

Validation applies to the tested trajectories and hardware. For new scenes or control inputs, repeat the stock comparison before relying on the results. See [the PhysX license](LICENSE-PhysX.txt) for the upstream code adapted here.

### Fast paths for active contact

The solver keeps the running impulse in registers while visiting a serial arm in the original order. Each joint's position error uses the same delta motions, computed in parallel before the serial solve. Fixed links have dedicated slots in the shared array. During a solve the per-arm shortcut for drive-only joints requires zero static, viscous and legacy friction, zero accumulated friction and no static contacts on any non-root link. All dynamic contacts, passive motion limits and mount constraints still run. Other arms keep the general friction and static contact evaluation.

For up to 16 convex-mesh pairs, each uncached pair gets a block. At 128 or more candidates, a stable prefix sum compacts the triangles with contacts into up to 8,192 shared indices. Each patch starts at PhysX's deepest remaining triangle. A tie goes to the earliest warp lane and then to the earliest triangle within that lane. The block classifies triangles in parallel. Each patch has its own warp for reduction, with the same 32-triangle boundaries and retained contact lanes as the SDK. Unsupported counts and overflow use the original warp routine before any manifold is written. Cached manifolds remain untouched.

For mesh-mesh contacts the adapter packs each warp's retained contacts into disjoint ranges in parallel. The prefix sum keeps warp and lane order and puts the previous batch's points first.

### Testing the GPU routines

Build with the optional test executables, then reserve the GPU before running them.

```bash
tools/realtime/docker.sh --build --with-tests
tools/realtime/docker.sh --test-kernels
```

The contact test runs 1,024 pairs through both the pinned PhysX source and the accelerated kernel. It compares every emitted point, normal, separation, triangle index, manifold count and transform. Fixtures include identical depths, coincident points, sparse masks, curved surfaces, partial warps, the 8,192-triangle boundary and larger inputs. The graph test sends order-sensitive CUDA kernels through the real launch interceptor with changing arguments, partition counts and an unexpected launch. Repeat these checks and the fresh-process trajectory comparison when changing the compiler, GPU or adapter.
