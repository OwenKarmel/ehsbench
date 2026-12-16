# Isaac Sim measurements on the RTX 5060

See the [updated B601-RS measurements and file list](B601RS_RESULTS.md) for the coupled gripper, wrist stop and calibrated reset. Earlier performance results predate those changes.

This report records the original physics validation and camera configurations, including the earlier 8 Hz setup. For the independent 30 Hz camera branch see the [VR delivery measurements](VR_CAMERA_RESULTS.md).

Tests ran on December 15–16, 2026 ET with a Ryzen 7 5700X, one RTX 5060 with 8 GB, driver 620.73, Arena image `isaaclab_arena:a72262a0f1`, Isaac Sim 6.2.0 RC 14 and PhysX GPU 110.4.4. Each physics benchmark started a fresh process with one simulated environment. Rates divide simulated time by wall time. Averages above 1× can include missed deadlines. Unless stated otherwise the clock excludes startup, asset loading, reset, settling, initial policy planning and post-run checks.

Use the [validation guide](README.md) for the launch and comparison commands. The development machine also has a local report under `.cache/validation-20261215/index.html`. It contains per-tick plots, JSON links, test images and links to the corresponding camera audits. Raw physics archives are kept next to the JSON reports. Run `./verify.sh` there for a CPU-only check with the existing Arena Docker image and networking disabled. In a Python environment with NumPy, use `python3 verify.py`. Add `--strict` to fail on the observed net force differences or `--require-realtime` to reject a policy averaging 1× or lower. Generated data and binaries are outside Git.

## Two-arm EHSBench

The B601-RS arms use 30 Hz control, eight 1/240 s physics steps per command, 192 position iterations and one velocity iteration. All six tasks use seed 0. The **stock** and **replay** columns compare independent runs of the same recorded actions with physics tracing. **Live** includes fresh policy decisions, scene updates and four 640 × 480 stage cameras at 8 Hz. The p95 time and peak delay refer to the live run. Peak delay is the largest backlog that would accumulate with one new command every 33.33 ms, allowing earlier delays to drain.

| Task | Commands | Stock | Replay | Live | p95 ms | Peak delay ms | Camera Hz |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lift_tube` | 390 | 0.126× | 1.128× | 1.237× | 30.8 | 4.8 | 7.99 |
| `lift_bottle` | 599 | 0.118× | 1.054× | 1.127× | 32.2 | 3.7 | 8.02 |
| `pick_place_tube` | 742 | 0.122× | 1.101× | 1.188× | 31.3 | 9.3 | 8.02 |
| `pick_place_bottle` | 772 | 0.120× | 1.092× | 1.193× | 30.7 | 6.9 | 8.02 |
| `open_tube` | 3,080 | 0.122× | 1.077× | 1.168× | 32.0 | 61.2 | 8.00 |
| `open_bottle` | 1,966 | 0.124× | 1.077× | 1.179× | 31.4 | 57.5 | 8.01 |

All 7,549 replay commands produced exactly matching sampled joint and object motion across 60,392 physics steps and identical control-rate finger contact forces and outcomes. All 9,421,152 per-step components of the joint wrenches, normal contact forces and friction forces matched stock exactly. On both opening tasks the original stock run and a second stock run with force logging also agreed on every field they shared. Separate checks covered 45 ticks each of seed 7 bottle lift and tube placement, 120 ticks of seed 3 motion and a 286-tick scripted lift.

All six live policies completed and matched all reference commands. The aggregate live rate was 1.175×. Across the live runs, 86 ticks exceeded 33.33 ms. The camera checks decoded 6,856 JPEG images after timing. The renderer missed 0 camera sets.

### CPU planner comparison

The kinematic test fixture paired the original Python implementation (EHSBench `44ea95d`, MrRobo `f245801`) with the updated policy and native IK (EHSBench `4cffaa9`, MrRobo `62039d4`). At seeds 0, 1, 3, 7, 19, 31, all 42,275 joint command vectors were identical and the two versions agreed on all 36 outcomes. Both completed 36 tasks successfully.

The table gives accumulated CPU time on the calling thread. Each build ran on the same pinned core with single-threaded BLAS. These measurements isolate planner work and exclude simulated physics, graphics and scheduler delays.

| CPU measurement | Original | Optimized |
| --- | ---: | ---: |
| Initial planning | 205.42 s | 2.69 s |
| All policy decisions | 179.46 s | 15.39 s |
| Longest single decision | 15,674.1 ms | 46.3 ms |

The six live timings above used the earlier native solver from `0897b46`. The subsequent change checks that a relative rotation is already orthogonal before telling SciPy to omit its general matrix validation. The native solver and current Python fallback both reproduced all 7,549 live commands when recomputed from the measured stock observations with [the CPU check](README.md#recheck-planner-decisions-offline). Their total decision times were 2.72 s and 7.09 s, respectively. The longest native call on those measurements took 43.2 ms.

## Camera and teleoperation tests

The default EGL stage renderer uses the live poses, exported scene and camera calibrations. Its lighting and shadows can differ from Isaac RTX. A paced stage run requested all four cameras on all 390 control ticks. It returned 389 complete sets, with the last request still in flight, and decoded 1,556 images. The follower received 29.91 sets/s with p95 age 33.91 ms from snapshot to pickup. The age includes the wait for the next control tick. The worst control lateness was 5.58 ms.

Synchronous Isaac RTX at 8 Hz ran the lift at 0.809×. Rendering the same stage in an independent Kit process on this GPU reached 1.027× and 7.98 sets/s, with p95 age 99.4 ms and up to 311 ms of accumulated control delay. The worker is experimental. For this machine use the stage renderer for interactive work.

The following checks used ROS 2, a loopback WebSocket client sending controller poses at 72 Hz, and the real simulated follower. The hand test uses forward kinematics to generate controller poses. The leader solves inverse kinematics again, and the gripper is driven with the thumbstick. The test sends no target joint trajectory over the wire. Rates show the slowest of four ROS streams and three video panels. ROS frame counts use the duration of the observed follower ticks. For earlier logs this was recomputed from recorded counts and rates. WebSocket rates cover the connected client interval, which can start later in demo mode. The last column measures the highest panel p95 from ROS publication to WebSocket receipt using uniquely matched JPEGs. It excludes rendering, headset decoding, Wi-Fi and display latency.

| Test | Target Hz | Follower Hz | ROS Hz | Panel Hz | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Right-hand lift | 8 | 30.05 | 8.01 | 8.01 | 20.4 |
| Both controllers | 8 | 30.10 | 8.16 | 8.17 | 16.2 |
| Watch demo | 8 | 30.05 | 8.03 | 8.09 | 20.1 |
| Switch task and mode | 8 | 30.05 | 8.03 | 8.03 | 18.1 |
| Both controllers, original leader | 30 | 30.10 | 29.97 | 24.94 | 31.6 |
| Both controllers, video worker | 30 | 30.11 | 29.86 | 30.01 | 5.2 |
| Separate RTX demo | 8 | 29.64 | 7.25 | 7.25 | 20.0 |
| Extracted source bundle | 30 | 30.05 | 29.92 | 29.99 | 4.9 |

The original leader fell short at 30 Hz. Its 50 Hz loop could only send every other tick under the frame limiter. With the VR bridge at `8549768`, the video worker sends independently. The source bundle uses this revision. Its 30 Hz hand-guided lift ran here with the local sm_120 adapter and local caches. It raised the tube 15.02 cm and delivered 29.99 packets/s to each panel. The separate RTX demo lifted the tube but missed the requested 8 Hz. It took about 140 s to start, including at least 70 s of shader compilation, and had a 1.58 s video gap.

A Chromium test opened the live teleoperation page, selected **Watch demo**, hid and restored the screens and watched the robot lift a tube from a new layout. The page received 2,013 state messages and 114 video messages per panel. The task succeeded and there were no reported page errors.

### Combined 30 Hz camera build

An additional test used snapshots of the parallel VR work, EHSBench `15e31de` with VR bridge `d7dd151`, on the same solver. The bridge tags every JPEG with a stream ID, sequence and timestamps. The age below runs from simulator pose sampling through rendering, ROS and receipt by a secure WebSocket client. Active rate measures the first to last packet. Full rate includes the terminal hold. Values are the slowest rate or largest delay among the three panels.

| Test | Follower Hz | Active Hz | Full Hz | p95 render ms | p95 age ms | Peak age ms | Skipped or repeated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two hands and two camera switches | 30.00 | 29.99 | 30.03 | 6.23 | 10.99 | 12.47 | 0 |
| Hand-guided lift | 30.05 | 29.96 | 28.76 | 6.56 | 10.79 | 12.23 | 0 |
| Hand-guided lift with desktop viewer | 30.05 | 29.96 | 28.69 | 21.53 | 38.30 | 38.97 | 0 |

The hand-guided lift raised the tube 15.01 cm. The whole-episode camera rate failed its 30 Hz check. EHSBench had finished the physical task while the follower was still checking that success persisted. During that final interval of about 0.6 s there were no new physics poses to render. This build stops submitting frames at that point. A physical headset and the dual-Ada workstation remain untested.

During another hand-guided lift the tube rose 15.18 cm. A second viewer used Chromium on the loopback HTTP endpoint, the same route used over USB. The controller client used the secure WebSocket. The table covers 11.20 seconds of active motion with software WebGL at 1100 × 720. Page instrumentation counts a draw when the panel mesh submits the new image. It estimates age using the client and server clocks. It excludes hardware scanout, headset compositing and Wi-Fi. The timing round trip was 0.30 ms.

| Panel | Received | Decoded | Drawn | Drawn FPS | p95 gap ms | p95 age ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 335 | 335 | 335 | 29.91 | 34.50 | 40.85 |
| 2 | 335 | 335 | 335 | 29.91 | 34.30 | 42.37 |
| 3 | 335 | 335 | 335 | 29.91 | 34.40 | 43.27 |

The desktop reported 60.0 scene frames/s and 0 page errors. All three panels kept up with delivery during this sample. The original headless browser was missing NSS libraries needed for HTTPS. With those libraries in place the secure browser test passed on synthetic camera input. Camera age was higher with two clients. The single-client and desktop trials also used different container setups.

### Browser and controller validation

A separate loopback test exercised ROS, HTTPS and secure WebSockets using a synthetic moving pattern in four 640 × 480 camera feeds. It used software WebGL and the real page. The stereo test injected a simulated WebXR runtime at 384 × 384 pixels per eye. Each run lasted eight seconds. Times end at draw submission. These figures measure the browser and transport with a test source.

| Browser | Scene Hz | Slowest panel FPS | Highest p95 age ms | Decoded | Drawn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Desktop | 60.00 | 30.00 | 30.88 | 720 | 720 |
| Simulated stereo | 71.73 | 29.99 | 36.24 | 720 | 720 |

For a separate live Isaac run, a simulated right-hand controller drove the browser's own WebXR input path. Only the grip pose and gamepad changed in the test fixture. The page sent control packets, the leader solved IK and the physics follower drove both arms. The result was **task complete** with a measured rise of 15.18 cm. The follower published joint states at 30.06 Hz. The secure page sent 70.43 controller reports/s over a 12.01 s active interval. The software stereo target was 72 Hz at 384 × 384 per eye. It drew the scene at 70.47 Hz.

| Stereo panel | Received | Decoded | Drawn | Drawn FPS | p95 gap ms | p95 age ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 360 | 360 | 358 | 29.82 | 46.80 | 44.59 |
| 2 | 360 | 360 | 358 | 29.82 | 47.90 | 48.81 |
| 3 | 360 | 360 | 358 | 29.82 | 46.50 | 49.51 |

The video counters cover the first 12 seconds of the 15-second task, including the approach and grasp. The joint and vessel traces continue through the lift. Each panel replaced two decoded images with newer ones before drawing. No source or delivery gaps were recorded in that sample. All four ROS camera streams delivered 433 images each at 29.97 Hz between their first and last messages. Including the final success hold, that is 28.87 Hz over 15 seconds. The capture-to-draw measurement ends at browser draw submission and includes local transport. It excludes Wi-Fi and the headset compositor.

The first closing thumbstick sample preceded the first observed 0.1 mm of jaw travel by 7.5 ms in the leader command and 64.7 ms in the measured follower joint. This one observation includes ROS sampling. The clock alignment round trip was 1.11 ms. A physical headset still needs a hands-on test.

### Paced policies with four 30 Hz cameras

These tests paced the control loop to wall time. **Work rate** divides simulated time by the time spent doing work with pacing sleeps excluded. The delay column measures actual lateness against scheduled tick deadlines. The paced check permits one tick of delay and a frame request still in flight on shutdown. A missed deadline can coexist with a faster average.

| Task | Work rate | Slow ticks | Peak delay ms | Camera Hz | Sets received | Missed sets | Commands equal | Task success | Pacing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lift_tube` | 1.214× | 1 | 5.6 | 29.91 | 389/390 | 0 | Yes | Yes | Passed |
| `open_tube` | 1.163× | 112 | 57.2 | 29.99 | 3079/3080 | 0 | Yes | Yes | Missed |
| `pick_place_bottle` | 1.199× | 1 | 5.4 | 29.95 | 771/772 | 0 | Yes | Yes | Passed |
| `lift_bottle` | 1.146× | 14 | 9.1 | 29.95 | 598/599 | 0 | Yes | Yes | Passed |

The tube opening failed the pacing check. It exceeded one tick of lateness even though the task succeeded and camera throughput met the target. All 12,316 returned images decoded correctly. The last set was still in flight at shutdown.

## Isaac Lab coverage

Each environment took 600 control commands. These rates include the first step. Actions, physics state, joint wrenches, rewards, episode flags and resets matched stock for the recorded runs.

| Environment | Substeps | Resets | Stock | Accelerated | First tick ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Isaac-Cartpole` | 1,200 | 2 | 3.827× | 4.006× | 693 |
| `Isaac-Lift-Franka` | 2,400 | 1 | 2.085× | 2.246× | 333 |
| `Isaac-Reach-UR10` | 2,400 | 1 | 1.787× | 2.264× | 1288 |

## DROID Harbor

All 19 official tasks ran at seed 0 and placement seed 0. Each 15 Hz command runs eight 1/120 s physics steps with the original 32 position iterations, one velocity iteration and eight partitions. The clock starts at the first action and runs through the last step or RGB save. It includes intervening decisions and saves from the two native 256 × 256 cameras.

Both **stock** and **traced** include substep readbacks. Stock may solve the next five layouts during the terminal step. The accelerated run moves that work to setup. The **step only** columns use time inside the environment step and omit the final step in both traces. This comparison excludes intervening policy work and terminal layout generation. **Live** is a separate accelerated run with the same cameras, full cycle timing and post-run command and result checks, with substep tracing disabled.

| Task | Actions | Stock | Traced | Stock step only | Traced step only | Live | Live p95 ms | Success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `banana_in_bowl` | 144 | 0.426× | 1.201× | 0.537× | 1.241× | 1.141× | 76.3 | Yes |
| `banana_on_plate` | 151 | 0.351× | 1.160× | 0.522× | 1.205× | 1.130× | 75.3 | Yes |
| `banana_then_rubiks_cube` | 312 | 0.422× | 1.077× | 0.508× | 1.115× | 1.119× | 73.3 | Yes |
| `bbq_sauce_in_bin` | 345 | 0.362× | 0.983× | 0.466× | 1.021× | 1.0002× | 81.7 | Yes |
| `big_pumpkin_in_bin` | 171 | 0.271× | 1.018× | 0.470× | 1.057× | 1.024× | 97.2 | Yes |
| `bowl_in_bin` | 178 | 0.374× | 1.077× | 0.491× | 1.114× | 1.080× | 102.5 | Yes |
| `butter_above_raisin` | 154 | 0.395× | 1.107× | 0.484× | 1.138× | 1.112× | 79.9 | Yes |
| `clamp_in_right_bin` | 176 | 0.335× | 1.092× | 0.497× | 1.133× | 1.033× | 96.2 | Yes |
| `clutter_plastic` | 553 | 0.213× | 0.852× | 0.426× | 0.880× | 0.877× | 100.8 | Yes |
| `clutter_pumpkin` | 346 | 0.227× | 0.954× | 0.453× | 0.989× | 1.033× | 79.5 | Yes |
| `coffee_pot_in_bin` | 232 | 0.337× | 1.016× | 0.469× | 1.053× | 1.030× | 89.2 | Yes |
| `condiments_in_bin` | 880 | 0.266× | 0.856× | 0.433× | 0.883× | 0.924× | 93.8 | Yes |
| `food_packing_1_boxes` | 329 | 0.464× | 0.988× | 0.472× | 1.018× | 1.072× | 77.0 | No |
| `food_packing_1_cans` | 334 | 0.484× | 1.098× | 0.492× | 1.136× | 1.174× | 75.3 | No |
| `larger_object_raisin_box_in_bin` | 194 | 0.373× | 1.014× | 0.446× | 1.047× | 1.042× | 85.3 | Yes |
| `marker_in_mug` | 175 | 0.290× | 1.047× | 0.485× | 1.082× | 1.038× | 122.9 | Yes |
| `mustard_above_raisin` | 154 | 0.399× | 1.117× | 0.493× | 1.150× | 1.237× | 66.5 | Yes |
| `mustard_in_left_bin` | 151 | 0.362× | 1.143× | 0.505× | 1.182× | 1.187× | 67.2 | Yes |
| `mustard_in_right_bin` | 151 | 0.381× | 1.142× | 0.488× | 1.182× | 1.211× | 65.0 | Yes |

The live runs exceeded real time on 17 of 19 tasks and averaged 1.028× across all commands. The slowest task was `clutter_plastic` at 0.877×. 1,803 control cycles took longer than 66.67 ms. All live commands, termination flags and scores matched the corresponding stock traces.

The accelerated trace averaged 0.988×. All 5,130 actions, 41,040 rollout substeps and 2,584 settling substeps matched the stock motion. Joint wrenches, flags and scores matched exactly. The solver fused 40,849 rollout steps, submitted 140 further steps through CUDA graphs, and ran 51 through the original path.

**Strict force parity failed on all 19 tasks.** Only the net contact sensors differed. Among 21,404,408 values, 76,804 of 474,192 sensor components differed. The largest absolute deviation was 0.00006104 N near −303.8 N in `butter_above_raisin`, twice the float32 spacing there. Four independent stock repeats also had net force differences. Strict comparisons continue to report them.

Both implementations completed 17 tasks successfully. The oracle reached its 15-call budget on `food_packing_1_boxes` and `food_packing_1_cans`, with partial scores of 0.40 and 0.25 respectively. The task budget was unchanged.

Both the traced and live camera audits compared 10,298 images with stock, including initial observations, in each run. All images were present and nonblank, with no consecutive duplicates. Every stream aligned better at the same tick than with a one-tick offset. With the unused viewport disabled, each run differed from stock in 6,936 images. The largest mean absolute difference per stream was 0.748 of 255 levels. One pixel channel could differ by 113 levels. With `EHSBENCH_DISABLE_VIEWPORT=0`, both camera streams for `banana_in_bowl` matched byte for byte across 290 images. Retest exact image parity for each required scene.

### Repeated stock contact readings

These four tasks ran a second time with the stock physics implementation. Motion, joint wrenches and results matched in every pair. The table compares each run to the same stock reference. The accelerated run changed more net force components in all four cases. In the butter task its largest error was twice the stock repeat’s largest error. These samples show that the readings can vary even in stock. They do not establish equivalent numerical behavior.

| Task | Components | Changed in stock repeat | Changed with acceleration | Stock peak Δ N | Accelerated peak Δ N |
| --- | ---: | ---: | ---: | ---: | ---: |
| `banana_in_bowl` | 6,912 | 1,083 | 1,345 | 9.537e-07 | 9.537e-07 |
| `butter_above_raisin` | 7,392 | 1,552 | 1,706 | 3.052e-05 | 6.104e-05 |
| `marker_in_mug` | 8,400 | 2,213 | 2,416 | 1.907e-06 | 1.907e-06 |
| `mustard_in_left_bin` | 7,248 | 108 | 143 | 3.815e-06 | 3.815e-06 |

### Remaining timing limits

The two misses already exceed the 66.67 ms budget inside the environment step alone. Both use the original camera observations. The clutter run fused all 4,424 physics steps, so removing solver fallbacks cannot fix that case. The barbecue sauce task finished only 4.4 ms ahead of its 23 s duration. Treat that result as borderline. These are single measurements per task, without a statistical margin.

| Task | Step mean ms | Full cycle mean ms | Reduction needed per cycle ms | Peak delay ms | Setup s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `clutter_plastic` | 73.48 | 76.05 | 9.38 | 5419.9 | 175.8 |
| `condiments_in_bin` | 69.83 | 72.13 | 5.47 | 5151.9 | 99.9 |
| `bbq_sauce_in_bin` | 64.26 | 66.65 | 0.00 | 637.5 | 112.0 |

Prioritize measuring dense contacts and native render cost separately in the two slow scenes. Keep the joint and object traces, contact sensors, camera alignment and oracle scores as regression checks. More randomized placements and repeated launches are needed to establish reliable headroom. Investigate the net force reductions separately from measured motion. The four stock repeats show that stock itself can produce different force readings.

## Rechecking on the other workstation

The [workstation guide](README.md#two-rtx-5000-ada-cards) covers storage, driver compatibility and selecting the graphics card by PCI address. The sm_89 build was cross-compiled only. Run preflight and the kernel tests locally on that machine before trusting timings. Preserve the PhysX plugin check when changing images.

The local CUDA checks covered 1,024 convex–mesh pairs, 24,576 projections, 4,096 mimic solves, 2,245 batch scans, 4,096 rigid reductions, 4,096 surface solves, 4,096 fallback cases, 265 layouts and ordered graph replay. The EHSBench and MrRobo CPU test suites passed 197 and 97 tests respectively.
