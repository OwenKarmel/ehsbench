# Real-time Isaac Sim control and validation

See the [updated B601-RS measurements and file list](B601RS_RESULTS.md) for the coupled gripper, wrist stop and calibrated reset. Earlier performance results predate those changes.

The [cross-arm replay guide](CROSS_CONTACTS.md) covers palm, fingertip and forearm impacts, loaded bottle turns, regrasping, cap slip, tight seals and the separate 2× timing check. Its stress commands are for simulation only.

The [30 FPS camera results](VR_CAMERA_RESULTS.md) cover the six live manipulation tasks, ROS 2, stereo WebXR, hands moving under simulated controller input and tests under constrained bandwidth.

Use the opt-in launchers from the repository root. The adapter targets one simulated environment in the pinned Arena image. EHSBench uses two B601-RS arms, 30 Hz control, eight 1/240 s physics steps per action, 192 position iterations and one velocity iteration. The DROID Harbor tasks use their own controller and physics settings. Neither benchmark drops physics steps to catch up.

The [measured results and remaining timing limits](RESULTS.md) give per-task throughput, missed deadlines, contact comparisons and camera latency. The two-arm live timings include policy and image generation. See the [offline policy check](#recheck-planner-decisions-offline) to test a new IK build on saved observations without a GPU.

## Optional packages

For ordinary Isaac Lab Arena, launch EHSBench directly with `EHSBENCH_REALTIME` unset. The existing `tools/realtime/docker.sh --baseline` command also bypasses acceleration. No extra packages or native build are needed for either path.

The launchers recognize sibling checkouts of `isaac-sim-accelerator` and `isaac-camera-streams`. Override their locations with `ISAAC_ACCELERATOR_ROOT` and `ISAAC_CAMERAS_ROOT`. Docker mounts the checkouts read-only. A host Python installation alone does not make a package available inside Docker.

For direct Python use, install the packages for the features you need in the Arena interpreter. From the EHSBench root, these commands use local sources.

```bash
python -m pip install -e ../isaac-camera-streams  # VR image delivery and render workers
python -m pip install -e ../isaac-sim-accelerator  # optional, Python 3.11+
python tools/realtime/build.py --with-tests       # accelerator and B601-RS CPU IK
```

The full CPU test suite uses the camera package. The core simulation and task tests run without either package. To use VR with stock physics, install the camera package and set `EHSBENCH_PHYSX=stock` for the realtime launchers. The optional Lab control optimizations are available when the accelerator package is present. Otherwise `run.sh --lab` in stock mode delegates directly to Isaac Lab. An explicit accelerated run fails if its package or build is missing.

For other benchmarks, install the accelerator independently and use `python -m isaac_sim_accelerator.build` and `python -m isaac_sim_accelerator --lab -m my_task`. The standalone launcher uses its own cache. Existing EHSBench builds continue to use `.cache/realtime` and the same native ABI.

## Start here

Reserve the GPU first. On the shared Ithaca machine use `gpucal list`, then `gpucal add` for an available slot. The Linux launchers assume Docker with NVIDIA GPU support and the local image `isaaclab_arena:a72262a0f1`. The build downloads pinned PhysX sources and CUDA 12.8.1 compiler components. It needs no GPU. The remaining checks use the GPU. Rebuild after changing C++ or CUDA sources.

```bash
tools/realtime/docker.sh --build --with-tests
tools/realtime/docker.sh --preflight
tools/realtime/docker.sh --test-kernels
```

The default architecture is `sm_120` for the RTX 5060. For the RTX 5000 Ada cards, [use the workstation settings below](#two-rtx-5000-ada-cards) before building. Set `OMNI_KIT_ACCEPT_EULA=YES` only if you accept NVIDIA's terms.

```bash
export OMNI_KIT_ACCEPT_EULA=YES
tools/realtime/docker.sh --scripted --pace --require-realtime
```

With no task options this exercises both arms for 300 control ticks. The scripted command above replays the full fixture and must lift the tube on its final tick. Measured time excludes startup, reset and settling. Unpaced runs measure throughput. With `--pace` the benchmark sleeps when ahead and checks whether cumulative lag ever exceeds one control period. Averages above 1× can coexist with late ticks. The report estimates how much work would queue if new commands arrived at fixed intervals. Read `max_backlog_ms` for the worst delay and `backlog_tick` for the first tick with that delay, counting from one. A fast tick can catch up with earlier delays. It cannot bank time for future inputs. Use `max_lag_ms` in paced runs to see actual lateness including OS scheduling.

## Try the simulated robot in the headset

Use the [camera setup and timing guide](VR_VIDEO.md) for camera-based operation, synthetic CPU tests and the stereo Chromium check. The container runs the WebXR server, the ROS 2 Jazzy leader and the simulated two-arm follower. Set `VRLB` to the matching spectator-enabled `vr-leader-bench` with the `--require-follower` flag, independent video publication and per-image timestamps. Set `MRROBO` to the EHSBench policy checkout. The first use installs supplemental Python packages in the host cache. Run `tools/realtime/vr-docker.sh --prepare` to install those packages in advance.

```bash
tools/realtime/vr-docker.sh --mode demo --task lift_tube
```

In another terminal, with the Quest connected over USB and debugging authorized, run `adb reverse tcp:8442 tcp:8442`. Open `http://localhost:8442/` in the headset browser and select **Enter with passthrough**. The desktop browser also works as a spectator. The server binds to loopback by default. The ROS discovery range is local to the host, with domain 137 by default. Use a dedicated domain and keep this demo separate from physical robots.

- **Watch demo** runs the policy against the current simulation. Use the sticks to move or the grips to reposition and scale the room.
- **Teleoperate** lets each controller drive one arm. Hold a grip to start and move, then push that stick forward or back to open or close the gripper. Switch task or mode from the menu.
- Press Ctrl+C at the terminal to stop. Remove a USB mapping you created with `adb reverse --remove tcp:8442`.

For camera teleoperation, open `http://localhost:8442/?view=cameras&video=1` over the USB mapping. Tap **B** or **Y** to cycle the center camera. The independent video publisher defaults to 30 FPS per screen. It avoids the earlier 25 FPS ceiling caused by polling on 50 Hz control ticks. These checks use the four-camera 30 Hz default.

```bash
tools/realtime/vr-docker.sh --check teleop
tools/realtime/vr-docker.sh --mode teleop --task lift_tube --camera-hz 30 --stream-fps 30
```

### Test without a headset

```bash
tools/realtime/vr-docker.sh --prepare-browser
tools/realtime/vr-docker.sh --check teleop --browser
tools/realtime/vr-docker.sh --check lift
tools/realtime/vr-docker.sh --check demo
tools/realtime/vr-docker.sh --check switch
tools/realtime/vr-docker.sh --check demo --renderer isaac-worker --render-device 0
tools/realtime/vr-docker.sh --benchmark --task open_tube --require-realtime \
    --save-commands .cache/open_tube.npz --save-timing .cache/open_tube-times.npz
```

The checks use an isolated Docker network. They compare the page served over local HTTP and self-signed HTTPS. A synthetic WebSocket client drives the grips or watches a demo while a ROS subscriber measures the simulated joints. The switch check selects a new task through the headset menu and changes from teleoperation to a bottle-lifting demo without restarting Kit. These checks exercise the message transport and decode each received JPEG. They cannot measure motion-to-photon latency on a physical Quest. The benchmark runs the actual policy, simulation, stage poses and camera worker without the network. It reports setup and initial planning separately, measures every subsequent decision, verifies the clock and decodes the last full set of images.

The `lift` check operates the right hand in teleoperation mode. A separate model converts a successful reference joint path to hand poses, then the test client sends controller poses, squeeze and thumbstick input over WebSocket. The running leader solves IK and sends joint targets to the follower over ROS. The check requires both a measured 15 cm rise and task completion. It uses seed zero and the known layout. It does not perceive the tube from the images.

The check measures all four ROS streams and three WebSocket panels over their respective observer intervals. A client can join after the robot starts moving. It reports both whole-episode rates and active rates using timestamps of actual simulator steps. The latter exclude any final static success hold. A skipped frame during motion still counts against the active rate.

`ready_to_client` matches producer and observer timestamps by stream and capture sequence. `video` adds capture-to-receipt time, bandwidth, missing sequences, and distinct decoded pixels per active second. With `--browser`, the page also reports first texture draw and confirmation using nonblocking WebGL fences. This excludes headset scanout. See [measurement definitions](VR_VIDEO.md#verify-the-real-simulation-without-a-physical-headset).

Use `--check-frames` in a benchmark to retain every delivered JPEG in RAM and decode each one after the timed loop. The check reports changes per view and rejects a blank frame, incomplete sets or a wholly frozen stream. Run again with `--reference-commands .cache/open_tube.npz` to check the decisions made by the live policy against the previous file. That option only reads the file after the policy finishes.

For camera timing add `--pace --camera-hz 30`. A completed control step supplies at most one snapshot. Lower rates carry fractional intervals, such as 8 Hz on a 30 Hz control clock. The worker renders one snapshot with one replaceable pending request and hands off completed JPEGs immediately. Compare `submitted`, `sets`, `missed_sets` and `max_gap_ms`. The worker measures submission through rendering and encoding as `ready_ms`, the wait before handoff as `wait_ms`, and their sum as `age_ms`. The benchmark stores individual times with `--save-timing`. Use `--profile-cameras 120` for a separate post-run capacity measurement on distinct poses.

The default stage renderer exports USD geometry, transforms and materials, then renders four calibrated 640×480 views from the most recent live poses in a separate EGL process. It encodes JPEGs at 30 Hz by default and replaces a pending view when busy. The headset can also display the scene in 3D. The stage renderer uses rasterized lighting and shadows. The DROID harness below always uses its original Isaac cameras.

For native Isaac RTX rendering, select `--renderer isaac` to run camera work on the simulation thread. The experimental `--renderer isaac-worker` starts another Kit process. It opens a flattened USD copy once, keeps its physics stopped and applies the current body poses and calibrated camera matrices for each render. It needs room for a second Kit instance. Lighting, temporal history, and JPEG compression can produce different pixels. The separate scene only follows the exported body poses. Use the in-process renderer to observe other live edits or deformations.

For an existing local Isaac Lab and ROS installation, `REALTIME=1 tools/launch_vr.sh lift_tube both 0` runs the same stage follower. Set `CAMERAS="top right_wrist side"` for a subset and `CAMERAS=""` for control only.

## Two RTX 5000 Ada cards

The compiler targets CUDA 12.8. PyTorch in this image uses CUDA 13.0. [NVIDIA lists driver branch 580](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) as the minimum for ordinary CUDA 13.x minor version compatibility. Treat driver 570.207 as a compatibility risk. A cross-build cannot verify execution, numerical equivalence or speed on Ada. The preflight verifies the GPU PhysX plugin hash, executes a real PyTorch CUDA operation, checks the selected device and loads the compiled modules. Even stock PhysX requires a working image and driver.

Put the checkout, caches and results on `/data`. Run `python3 tools/realtime/check_storage.py` on the Docker host before importing an image. It reports the cache filesystem, Docker root and image store, and exits with status 1 if the image is missing. The development image reports 59.2 GB, exceeding the 41 GB available on the workstation root volume. Shared layers and temporary space affect the actual requirement. If using the [containerd image store](https://docs.docker.com/engine/storage/containerd/), verify its location separately. Docker's [daemon storage settings](https://docs.docker.com/engine/daemon/) explain why changing `data-root` alone leaves the default image store in `/var/lib/containerd`. For a custom containerd root, pass the actual path with `--image-store`. Use a distinct cache for each GPU architecture.

```bash
export EHSBENCH_HOST_CACHE=/data/$USER/ehsbench-cache
export CUDA_VISIBLE_DEVICES=0
tools/realtime/docker.sh --build --arch sm_89 --with-tests
tools/realtime/docker.sh --preflight
tools/realtime/docker.sh --render-devices
tools/realtime/docker.sh --test-kernels
```

The launchers request PCI bus order for CUDA. Check that the physics process sees the card at `0000:41:00.0`. The EGL worker accepts a GPU UUID, PCI address or EGL index. It uses [EGL_EXT_device_persistent_id](https://registry.khronos.org/EGL/extensions/EXT/EGL_EXT_device_persistent_id.txt) to match the UUID and the NVIDIA driver's PCI information. For the second card confirm `0000:82:00.0` in the device list and reserve both GPUs before the following benchmark.

```bash
export EHSBENCH_RENDER_GPU=0000:82:00.0
tools/realtime/vr-docker.sh --benchmark --task lift_tube --require-realtime
```

This splits the stage views from physics. The physics of one environment stays on one card. Test the stock comparison on the target before relying on a new build.

To try the separate Kit renderer, check Kit’s GPU list against the PCI addresses first. If Kit assigns the second card index 1, use `--renderer isaac-worker --render-device 1 --rtx-cuda-pci 0000:82:00.0`. The worker requests that Kit device and checks the CUDA readback card by UUID. Try `--rtx-tiled` to share a render product across all four cameras. Follow the [camera placement checks](VR_VIDEO.md#operate-the-robot) and confirm both processes with `nvidia-smi`. The two-card path still needs hardware validation.

## Check the B601-RS arms

Reset uses the calibrated pose on both arms. All six angles and the gripper travel are zero. The downward
pose in `robot.READY` is a secondary IK seed. The two roles are independent.

The [Seeed B601-RS guide](https://github.com/Seeed-Studio/wiki-documents/blob/docusaurus-version/sites/en/docs/Robotics/Robot_Kits/reBot_Arm/B601_RS/reBot_Arm_B601_RS_isaacsim.md)
documents a single motor and pinion. The [parts list](https://github.com/Seeed-Projects/reBot-DevArm/blob/main/hardware/reBot_B601_RS/README.md)
specifies two racks. Isaac drives `joint7` in metres of travel per side, from zero to 50 mm. Each passive
finger has a hard 1:1 PhysX mimic constraint to this coordinate. The axes point in opposite directions,
so equal positive travel opens the jaws symmetrically. Contact on either side loads the same drive.
The drive uses the combined stiffness, damping and force limits of the two former finger drives and
keeps the task's motor speed limit. These gains are a simulation estimate.

Self-contact is enabled between link 5 (green wrist cover) and link 2 (upper arm) on each arm. Four
convex pieces describe the housing, plug and two lugs so the folded pose retains the actual clearance.
Other same-arm pairs remain filtered. External contacts, including the table, other arm and labware,
remain enabled. The scripted approach leaves room for the wrist. Operators can still press the real
simulated stop with the controller. Rebuild the accelerator after updating these sources.

Generate a two-arm press and release. This is an Isaac simulation test. Keep it separate from hardware.

```bash
python3 tools/realtime/check_b601rs.py --write-probe .cache/stop.npz
tools/realtime/docker.sh --baseline --commands .cache/stop.npz --trace-forces --save .cache/stop-stock.npz
tools/realtime/docker.sh --reference .cache/stop-stock.npz --save .cache/stop-fast.npz
python3 tools/realtime/check_b601rs.py .cache/stop-stock.npz .cache/stop-fast.npz
```

The probe checks the reset, free opening, physical stop under load, release and return to rest.
Run the same Python check on a task trajectory saved with `--physics-trace` or `--trace-forces` to
measure jaw centering at 240 Hz. The lateral shift is half the difference between the two rack travels.
The test checks each rack against the motor too, so a stuck pair of jaws cannot pass just by staying centered.

## Check physics against stock Isaac Sim

The `lift_tube.npz` fixture holds only the joint commands recorded during a successful seed 0 scripted lift. Both runs simulate the grasp from reset. The fixture contains no object trajectory, sensor values or expected result.

```bash
tools/realtime/docker.sh --baseline --scripted --physics-trace --save .cache/lift-240.npz
tools/realtime/docker.sh --reference .cache/lift-240.npz --require-realtime
tools/realtime/docker.sh --scripted --require-realtime
```

The first command runs the stock simulator in a fresh process. New traces include the task and seed. Replay uses those defaults and rejects conflicting options. Supply the original task and seed explicitly for older traces. The second replays its inputs with acceleration and checks both speed and exact numeric equality. It compares all joint positions and speeds, all link and movable-object poses and velocities after every physics step, plus finger forces, success, termination and timeout at control rate. A discrepancy or unexpected step count fails the run. Omit `--physics-trace` on the baseline for a control-rate comparison. Use `--trace-forces` on the baseline to include every joint wrench and the existing contact sensors at physics rate. To check a live policy, replace `--scripted` with `--commands .cache/open_tube.npz` on the baseline and choose a separate path for the trajectory. The third command measures speed without the extra readbacks.

The same comparison works with the default moving-arm commands. Pass the same `--task` and `--seed` on both sides. For example, use `--seed 3 --steps 120` on the baseline and `--seed 3` on the replay. The saved action count determines replay length.

### Recheck planner decisions offline

Use the `open_tube.npz` demo commands saved in the [VR benchmark](#test-without-a-headset). While you still have a GPU slot, run the commands through the stock simulator and save its observations. You can reuse the trace for subsequent CPU checks.

```bash
tools/realtime/docker.sh --baseline --commands .cache/open_tube.npz --trace-forces --save .cache/open-stock.npz
tools/realtime/vr-docker.sh --check-policy .cache/open-stock.npz
```

Only the first command runs Isaac Sim. The second uses the Arena Python environment and MrRobo in a CPU-only container. It reconstructs each observation from the measured state before the command and the previous gripper targets. The planner must reproduce all 14 targets exactly on every call. Look for `"native_ik": true` in the report to confirm the native solver is active. The report includes CPU time for initial planning, decisions and the slowest call. Set `EHSBENCH_NATIVE_IK=0` to check the Python solver. Multiple full demo traces can be passed together. Scripted lift commands, headset input and the command-only recording do not contain the stock observations required here.

### Drive a registered Isaac Lab robot

The Lab harness runs one manager-based environment with a flat continuous action space on the Isaac Sim PhysX backend. It applies a repeatable command to every channel for 180 control ticks. Each substep captures the robot, rigid objects, joint wrenches and any contact sensors already in the scene. Each tick also checks the reward, termination and timeout, including automatic resets. Use the same task, seed and step count for both processes. The headline factor includes the first tick, including lazy GPU initialization. The report also shows the rate after that tick and the number of automatic resets during tracing. This tests simulation equivalence and throughput. It does not score a trained policy.

```bash
tools/realtime/docker.sh --baseline --lab-task Isaac-Reach-UR10 --save .cache/ur10.npz
tools/realtime/docker.sh --lab-task Isaac-Reach-UR10 --reference .cache/ur10.npz
tools/realtime/docker.sh --lab-task Isaac-Reach-UR10 --require-realtime
```

## Check an official DROID Harbor policy

The wrapper accepts the task directory name under `$MRROBO/harbor/droid`. Use a fresh output directory under `.cache` each time. Both processes run the policy against live observations. The harness records actions for comparison only. It checks the two original 256×256 camera streams, the saved frame identities, the physics clock, policy outcomes and the final score. Supplying `--placement-seed` also pins Arena's initial layout pool before the episode reset.

```bash
tools/realtime/oracle-docker.sh --baseline banana_in_bowl --placement-seed 0 \
    --out .cache/stock-banana --trace-forces
tools/realtime/oracle-docker.sh banana_in_bowl --placement-seed 0 \
    --out .cache/check-banana --trace --reference .cache/stock-banana/trace.npz
tools/realtime/oracle-docker.sh banana_in_bowl --placement-seed 0 \
    --out .cache/fast-banana --reference-commands .cache/stock-banana/trace.npz \
    --require-success --require-realtime
```

The first two runs check physics and actions at every step, including a separate trace of the settling motion. The comparison uses exact numeric equality. Read `differences` in `benchmark.json` if comparison fails. A policy can succeed even if an individual sample differs. In particular, very small differences in summed normal and tangential contact sensor readings also occurred across separate stock runs. Repeat the stock run with the same reference to measure that variability. Use `--trace` instead of `--trace-forces` on the baseline for a motion and action check without the additional force readbacks.

The final run measures throughput without physics tracing. It records policy actions and outcomes in `timing.npz`. The `--reference-commands` check compares them with stock and checks the saved score and settings when a sibling `benchmark.json` is available. It reads the reference only after the live policy finishes. This check covers control decisions and outcomes. Use the full trace pair above to check physics. The clock starts at the first command, includes subsequent policy decisions, camera rendering and saving, and ends with the last step or saved frame. Startup, settling, the first policy decision and final report generation are outside that interval. The report lists setup time and any layout precomputation. The top-level step times cover the simulator call. The `cycle` summary and `cycle_s` in `timing.npz` include the command loop through the next policy decision. The final interval ends when the last step or save completes. The total step count, per-step timings and complete RGB files are retained. Use a Python installation with NumPy at the repository root to check saved images separately.

```bash
python -m ehsbench.arena.oracle_frames .cache/check-banana --reference .cache/stock-banana
python -m ehsbench.arena.oracle_report .cache/check-banana --reference .cache/stock-banana
```

For an external cache use the corresponding host paths. The frame audit checks file completeness including the initial observation, blank images, repeated frames and the mean absolute RGB error in 8-bit levels. Compare the aligned error with the errors one frame ahead and behind. RTX frames can vary even with identical scene state.

When exact RGB matters, keep the desktop viewport active. On the local GPU this reproduced both original camera streams byte for byte in `banana_in_bowl` at seed 0. Other runs need their own checks. Hiding the viewport improved throughput but changed some RGB values, especially in the wrist view. The comparison below tests individual RGB values after timing. It reports the first different pixel, the number of changed frames and the largest channel difference per camera.

```bash
EHSBENCH_DISABLE_VIEWPORT=0 tools/realtime/oracle-docker.sh banana_in_bowl --placement-seed 0 \
    --out .cache/rgb-banana --reference-commands .cache/stock-banana/trace.npz
python -m ehsbench.arena.oracle_frames .cache/rgb-banana --reference .cache/stock-banana --require-identical
```

The offline trace report requires both saved traces and matching task, seed, layout seed and simulation settings. It checks the settling motion separately, then reports the number of changed components in each group, first differing sample, and the largest difference per field with both values and zero-based indices. For floating point fields it shows the spacing at the reference value. Any difference in the traces or score still causes a nonzero exit. The timing section separates the final call, which can include a new placement batch at automatic reset. The factor before that call measures simulator steps only. Use `rollout_factor` for the actual policy run.

## How the adapter works

The shared launcher supports Isaac Lab scripts that create their app with `AppLauncher`. Inside the Arena runtime use `tools/realtime/run.sh --lab my_script.py` or `tools/realtime/run.sh --lab -m package.module`. It sets the CPU physics worker count to zero unless provided explicitly and enables the adapter on the first simulation step.

- `--baseline` bypasses the wrapper. To keep the Lab controls while excluding the private CUDA adapter, set `EHSBENCH_PHYSX=stock`. This is also a way to try the control path when the GPU plugin version differs. Retest compatibility with that Lab version.
- For one CUDA environment, an eligible damped pose controller captures its tensor calculations in a CUDA graph. It checks current tensor identities, reads live poses and Jacobians, and writes the resulting targets every substep. Set `EHSBENCH_CONTROL_GRAPH=0` to disable it. Set `EHSBENCH_WARP_COMMANDS=0` to turn off reusable Warp commands for sensor timestamps and target writes.
- If explicit reset consumes the last precomputed Arena layout, the adapter prepares the next batch during setup. This moves the layout solve out of the terminal automatic reset. Set `EHSBENCH_PREFILL_LAYOUTS=0` to keep the original scheduling.
- In camera-enabled headless mode the adapter can stop updates to the unused desktop viewport. Set `EHSBENCH_DISABLE_VIEWPORT=0` to restore them. On the pinned PhysX backend, headless RTX cameras also use the built-in on-demand Fabric refresh. Each capture requests the latest transforms. For custom code that reads Fabric between captures set `EHSBENCH_ON_DEMAND_FABRIC=0`. Contact sensors still refresh their PhysX buffers on every substep.

### Solver paths

For two floating serial arms with optional terminal branches, the single-partition solver checks joint order, fixed links, parent links, velocity slots and slab order. It handles up to 14 links per arm. After rebuilding, set `ISAAC_ACCELERATOR_CROSS_ARM=1` to enable collisions between the two articulations. Set `ISAAC_ACCELERATOR_SEAL=1` for the feedback checkout's supported seal drive and compliant contact rows. Either flag raises the limit across both arms from 20 to 64 contact endpoints. A cross-arm contact consumes two. Unsupported layouts use the existing fallback.

When the accelerated backend and either flag are active, the live state reader tries to group the joint, object and jaw reads into six calls. It verifies body and filter order and uses the individual views for a different layout. For the ordinary single success predicate, a pending control tick updates the Arena step counters directly. Episode boundaries, custom trackers, and positive transitions use the Arena progress path. The stock benchmark always uses the original reader and tracker.

The tight variant reads the two ordered object poses before each brake update. It waits for the copy into a reusable host buffer, then passes an independent snapshot to the observer. During contact audits it compares that snapshot with both original Isaac reads before applying the brake. An incomplete pair uses the original views. The drive still updates at the physics rate.

For one fixed-base articulation the adapter checks the entire tree, joint types, coupled joints, limits, static contacts and dynamic contact chains. Supported trees have up to 32 links, limited single-axis joints, no self constraints or tendons and a single active solver island. Up to 16 partitions and 64 slabs are supported. The solver accepts up to 256 moving articulation patches and 448 rigid pairs, subject to a combined limit of 896 moving rigid endpoints. A parallel scan maps packed batches to pairs and rejects invalid widths or counts before the solver touches velocities. Every input must have one predecessor and every chain must terminate in the correct averaging slot. Seven warps process the rigid pairs and average the velocities while the first warp solves internal joints. The tree and rigid contact lanes synchronize through the last partition that includes an arm contact. Later rigid partitions wait only for the other rigid warps. When the tree has no moving contacts, the rigid warps can also apply gravity independently.

Moving objects can share up to 264 static contact patches. Each lane processes up to 16 consecutive patches and the warp combines these partial results in order. Larger totals use a separate ordered pass. The per-body guard remains 144 patches.

For a body against stationary surfaces, the solver caches the moving end and reciprocal responses of up to four normal rows and two friction pairs per patch. Every patch on that body must have zero target velocity, unlimited normal impulses, unit angular scaling for the moving body, and zero inverse mass and angular Jacobians at the other end. If any check fails the entire body keeps the general representation. One shared buffer holds compact rows and articulation contacts. Larger sets spill into separate device buffers without changing iteration order.

A single warp sums the contact impulses for different links in parallel. Each link preserves PhysX's accumulation order. The solver retains rigid velocities in shared memory between iterations when it can also resolve the local static contacts. For coupled joints whose paths share the first seven moving links, the solver unrolls that part of the path. It checks the joint and path masks before taking this shortcut.

Other layouts can submit recognized repeated position iterations as CUDA graphs. The cache holds up to 512 graphs per solver thread. A new set of functions, launch dimensions, shared memory sizes or argument bytes executes directly first. Subsequent graph replays require an exact match. The graph stores no simulation results. Unknown sequences flush the queued prefix in order. A violation of the assumptions of an already submitted fused batch stops execution.

| Counter | Meaning |
| --- | --- |
| `fused` | Steps that used a fused solver |
| `graph_steps` | Steps accelerated by graph submission without fusion |
| `graph_iterations` | Position iterations submitted as graphs, including those in steps that also used fusion |
| `multi_partition_iterations` | Graph iterations containing multiple partition solves |
| `stock` | Steps using neither solver optimization, including cache warmup |
| `last_fallback` | Last diagnostic code, including 64 for a sequence mismatch and 512 for a cold graph cache |

## Use with an EHSBench policy

Inside the Arena environment, wrap the normal Python command with `tools/realtime/run.sh`. For a policy in `my_policy.py`, use the following command from the repository root.

```bash
tools/realtime/run.sh "$ISAACLAB_PATH/isaaclab.sh" -p my_policy.py
```

Construct `EHSBenchEnv("lift_tube", cameras=False)`, call `reset`, supply 14 absolute joint targets to `step`, and reset again on `result.done`. The caller controls pacing and policy computation time. Launching without the wrapper selects stock Isaac Sim.

The wrapper sets a process-local `LD_PRELOAD`. It leaves Isaac Sim's installation and libraries unchanged. Activation checks the loaded GPU PhysX plugin's SHA-256 digest and GPU architecture (`sm_120` or `sm_89`). Unsupported configurations fail at startup. The CUDA code uses private layouts from this build. A plugin upgrade requires a new compatibility check and trajectory comparison.

For the six-axis arms the wrapper also enables a host helper for forward and inverse kinematics. It calls NumPy's OpenBLAS library with the original matrix order. The helper requires the pinned Python wheels and a centered joint chain. Other configurations use Python. Set `EHSBENCH_NATIVE_IK=0` to compare against the Python implementation in the same runtime.

The accelerator distributes triangle tests across GPU threads and preserves contact ordering. After each transform update, a separate CUDA stream computes mesh contact candidates from a snapshot. The live collision step checks the pair, transforms and geometry before using the candidates. A mismatch invokes the original collision routine.

The adapter checks the constraint layout before combining TGS position iterations. With both contact switches off, PhysX retains the first and last position iterations. With either switch on, the adapter may also combine those iterations after validating the entire first dispatch sequence. PhysX handles the velocity solve and final writeback in both modes. See the solver counters above for the path used on each workload.

When EHSBench launches Kit, the mode sets `/persistent/physics/numThreads=0` for the single GPU scene. If you supply an existing app, pass that setting at launch for comparable timing. Arena evaluates task progress once per control tick and handles episode boundaries. The fast path skips repeated writes of unchanged implicit actuator targets and unused training bookkeeping.

With either contact switch enabled, a single-scene control step can set both arms' position targets together and read the state from ordered PhysX views. The adapter checks prim paths, joint order and jaw filters and falls back to the individual views for a different layout. When CUDA graph capture is available, only the tensor operations that pack the state run in the graph. New buffers or spectator links invalidate it. Each tick still reads fresh physics data and copies a separate snapshot to the host.

For the standard one-step success predicate, the control loop checks Arena's current runner, progress index and episode counters. It evaluates the same task function on the live state and lets Arena record success using that snapshot. Timeouts, resets, changed predicates and more complex progress rules stay with Arena.

Validation applies to the tested trajectories and hardware. For new scenes or control inputs, repeat the stock comparison before relying on the results. See [the PhysX license](LICENSE-PhysX.txt) for the upstream code adapted here.

### Fast paths for active contact

The solver keeps the running impulse in registers while visiting a serial arm in the original order. Each joint's position error uses the same delta motions, computed in parallel before the serial solve. Fixed links have dedicated slots in the shared array. During a solve the per-arm shortcut for drive-only joints requires zero static, viscous and legacy friction, zero accumulated friction and no static contacts on any non-root link. All dynamic contacts, passive motion limits and mount constraints still run. Other arms keep the general friction and static contact evaluation.

At a joint with zero stored limit impulses, the solver uses outward-rounded travel bounds to check whether either stop is reachable. If either stop could engage or the speed could exceed its limit, the solver evaluates the full limit equations. On small grasps, four CUDA lanes check the normal rows for each of up to eight endpoints. One lane applies the resulting impulses in the original order. Larger grasps keep the same row order and use the wider contact path.

For up to 16 convex-mesh pairs, each uncached pair gets a block. At 128 or more candidates, a stable prefix sum compacts the triangles with contacts into up to 8,192 shared indices. Each patch starts at PhysX's deepest remaining triangle. A tie goes to the earliest warp lane and then to the earliest triangle within that lane. The block classifies triangles in parallel. Dense patches use four warps each. One loads groups of 32 triangles. The other three test consecutive reductions from the same retained contacts, discarding later results as soon as an earlier group changes those contacts. This preserves the SDK group boundaries and reduction order. Unsupported counts and overflow use the original warp routine before any manifold is written. Cached manifolds remain untouched.

For mesh-mesh contacts the adapter packs each warp's retained contacts into disjoint ranges in parallel. The prefix sum keeps warp and lane order and puts the previous batch's points first.

### Testing the GPU routines

Build with the optional test executables, then reserve the GPU before running them.

```bash
tools/realtime/docker.sh --build --with-tests
tools/realtime/docker.sh --test-kernels
```

The contact test compares 262,144 contact selections and 2,560 convex–mesh pairs against the pinned PhysX source. It compares every emitted point, normal, separation, triangle index, manifold count and transform. Fixtures include identical depths, coincident points, sparse masks, curved surfaces, partial warps, the 8,192-triangle boundary and larger inputs. The projection test compares 24,576 stable radix passes and 6,144 full sorts with the SDK. The joint test compares 4,096 trees with different branch lengths, joint couplings and fixed links against the general mimic solver. It also checks 2,245 packed batch scans, including malformed widths, and 4,096 velocity averages with up to 64 slabs. The contact checks compare 4,096 stationary contact solves over eight successive iterations, reject 4,096 unsupported inputs, and exercise 265 shared memory layouts including spills. The seal test compares both bodies’ velocities and the brake impulse after 65,536 drive updates. The joint drive test covers 262,144 combinations of position limits, speed limits and accumulated impulses, including one-ULP changes at the travel bounds. The grasp test compares 73,728 parallel activity checks with eight and sixteen columns and 36,864 cached solves with the SDK, including both compliant spring models and partially filled warps. The graph test sends order-sensitive CUDA kernels through the real launch interceptor with changing arguments, partition counts and an unexpected launch. Repeat these checks and the fresh-process trajectory comparison when changing the compiler, GPU or adapter.
