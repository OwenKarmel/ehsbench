# 30 FPS camera teleoperation

See the [four-camera measurements](VR_CAMERA_RESULTS.md) for delivery rates, timing,
renderer comparisons and the limits of the virtual headset measurements.

Use the accelerated Isaac Lab launchers with the matching spectator-enabled VR bridge. Keep ROS in a dedicated
simulation domain. Both arms run at 30 commands per second with the original eight 1/240 s physics steps per
command, 192 position iterations and one velocity iteration. The four calibrated 640×480 cameras observe those
states. The camera worker never advances the simulator.

## Check video without starting Isaac

Run the following from the EHSBench root in the pinned Arena image setup. Point `VRLB` at the VR checkout
that includes `--require-follower` and `vr_leader_bench/ros/video.py`. The benchmark runs on a private Docker loopback with no GPU access.
Initial setup downloads supplemental packages. Browser preparation downloads Playwright and Chromium into the cache
and needs the host's Ubuntu x86-64 `libnss3` and `libnspr4` packages.

```bash
export VRLB="$HOME/vr-leader-live"
export MRROBO="$HOME/MrRobo-live"
tools/realtime/vr-docker.sh --video-bench --seconds 12 --input-hz 90 --jpeg-quality 80 --check
tools/realtime/vr-docker.sh --prepare-browser
VR_BROWSER_CPUS=4,5,6,7 tools/realtime/vr-docker.sh --video-bench \
    --xr --input-hz 90 --eye-size 384 --seconds 12 --jpeg-quality 80 --check --p95-video-ms 70
```

The synthetic benchmark sends four changing video feeds at 8, 15, 20, 24, 30 and 60 Hz through real ROS, the
leader, TLS WebSockets and a simulated headset. The default forwarding ceiling is 30 FPS per screen. Try
`--rates 60 --limit 60` to test the transport above the robot's control rate. With `--xr`, Chromium also runs
the actual WebXR application with a virtual stereo session and two tracked controllers. For example, add
`--rates 30 --rtt-ms 10 --down-mbps 100` to put the browser connection behind a simulated link.
The second WebSocket observer remains on direct loopback. The link applies fixed delay and TCP serialization.
It cannot reproduce every aspect of Wi-Fi.

### Try a headset with a camera recording

Use a recording made by `--check ... --save-frames NAME`. Set `EHSBENCH_HOST_CACHE` to the
same cache used to record it. The example assumes a lift saved as `my-lift`.

```bash
adb reverse tcp:8442 tcp:8442
tools/realtime/vr-docker.sh --replay-video my-lift 2>&1 | tee replay.log
```

Open `http://localhost:8442/timing` on the headset and enter VR with both controllers tracked.
Use `http://localhost:8442/cameras` to omit diagnostics.
The empty bench supplies only the controls and the three camera panels. Playback starts on XR entry,
stops when you leave or reach the end, and uses the recorded camera intervals. Add `--desktop`
to start when a desktop browser connects. If port 8442 is busy, choose an unused `VR_LOCAL_PORT`
and use it in both arguments to `adb reverse`. Remove the mapping you created when finished
with `adb reverse --remove tcp:8442`.

The display identifies recorded playback. The launcher starts a loopback WebSocket listener
without ROS, Isaac or any robot interface. It ignores the controls for motion. It reads complete
timestamp-matched sets and skips expired sets when late. It preserves the compressed pixels,
stream and sequence IDs. The timestamps start afresh just before the host reads each set.
Use `python3 "$VRLB/tools/headset_report.py" replay.log` to check the browser, link and controller
rate in this mode. These times exclude live control, rendering the camera image, encoding it
and passing it through ROS. Use separate logs for real teleoperation.

## Operate the robot

Follow [the build and preflight instructions](README.md#start-here) first. Reserve the GPU before these commands.
On the shared Ithaca PC use `gpucal list` and book a free slot with `gpucal add`. Use
`OMNI_KIT_ACCEPT_EULA=YES` only if you accept NVIDIA's terms.

```bash
tools/realtime/vr-docker.sh --task lift_tube --mode teleop --renderer stage \
    --camera-hz 30 --stream-fps 30 --jpeg-quality 80
```

With an authorized Quest on USB run `adb reverse tcp:8442 tcp:8442` in a second terminal. Open
`http://localhost:8442/?view=cameras&video=1` and enter VR or passthrough. The center view switches between
top and side with a tap of **B** or **Y**. The two wrist screens stay in place. Hold a grip to drive the matching
arm. While gripping, move the thumbstick forward or back to operate the gripper. Use the menu to reposition or
hide the screens. Stop with Ctrl+C and remove the USB mapping you created with `adb reverse --remove tcp:8442`.

To watch a scripted manipulation, select **Watch demo** or start with `--mode demo`. The URL above keeps the
original 3D spectator during a demo. To see just the camera feeds during both demo and teleoperation, use
`http://localhost:8442/?view=cameras&demo=cameras&video=1`. The root URL retains the 3D bench. Remove `video=1`
for normal use without the overlay or timing fences.

For a close view of the fingers open **`http://localhost:8442/cameras`**, or use
**`http://localhost:8442/timing`** with diagnostics. The latter is a shortcut for
`http://localhost:8442/?view=cameras&demo=cameras&layout=wrists&hz=90&video=1&report=1`.
The two wrist images sit under the external image in VR. Each 4:3 wrist view has 2.15 times
the original width and height. The client displays the same full camera frames. Select
**Bring here** to recenter them. Omit `layout=wrists` for a single row.

Try `http://localhost:8442/?view=cameras&demo=cameras&hz=90&video=1&report=1` to request a 90 Hz
session while recording headset statistics. Each 30 FPS image can then span three refreshes.
Leave out `hz` to use the headset default or try `&hz=72` if 90 Hz is too demanding. Unsupported
requests leave the rate unchanged. Check the measured `xrFps` separately from the nominal rate.

In a 90 Hz session, the camera view smooths early updates by default. A complete set can wait
for the third refresh after the previous exposure. The wait adds at most one refresh when all
three images are under 17 ms old and follow their preceding sequence. A slower link with a
3–20 ms round trip can also use this hold for sets under 40 ms old if all three took at least
15 ms to arrive. The next image can still replace a waiting image. Use `&cadence=0` on the
expanded URL for minimum latency. See `docs/VIDEO.md` in the VR bridge for the timing guards.

Use `http://localhost:8442/?view=cameras&video=1&report=1` to see the actual headset's measurements on the
leader terminal. Keep moving through several five-second intervals and inspect the JSON lines starting with
`[vr] video`. They contain scene and input rates, then main, left wrist and right wrist camera metrics.
The counters cover the reported interval. Percentiles use a rolling history. See
`docs/VIDEO.md` in the VR bridge for details. No images or hand poses are sent in these reports.

Record the leader output with `2>&1 | tee session.log` at the end of the launcher command.
For a 90 Hz teleoperation test, enable reporting on one headset and keep the robot active for at
least 30 seconds of full intervals. Run `python3 "$VRLB/tools/headset_report.py" session.log --check-hz 90 --min-seconds 30`.
Use 72 for a 72 Hz session. The checker examines every fully running interval. It requires at least
95% of the target input, scene and panel rates, p95 age through WebGL completion at or below
70 ms on all panels, and no duplicate sequences, reversed sequences, decode errors or skipped fences.

| Option | Default | Effect |
| --- | --- | --- |
| `--camera-hz` or `CAMERA_HZ` | 30 | Source sets per second. Zero disables capture. At most one exposure per completed control step |
| `--stream-fps` or `STREAM_FPS` | 30 | Leader limit per visible screen. The independent 50 Hz leader loop still sends commands and state |
| `--jpeg-quality` or `JPEG_QUALITY` | 80 | JPEG quality from 1 to 100. Try 70 if the measured link is bandwidth limited |
| `--jpeg-mbps` or `JPEG_MBPS` | 0 | Optional target for the combined JPEG payload in Mbit/s. Zero keeps quality fixed |
| `--renderer stage` | stage | Independent EGL renderer with USD geometry, calibrated poses, textures, lighting and shadows |
| `--render-device` | EGL default | EGL device number, UUID or full PCI address. An independent Kit worker needs a numeric Kit device |
| `--rtx-tiled` | off | One render product for all full-resolution views. Requires `--renderer isaac-worker` |
| `--rtx-cuda-pci` | match the numeric Kit index | Select the independent RTX worker's CUDA device by PCI address and check the image buffer's GPU UUID |
| `&sync=0` in the URL | camera view aligns | Draw independently. The normal layout can defer a partial set one refresh per new matching view, at most twice |
| `&cadence=0` in the URL | camera view smooths | Turn off the one-refresh hold for early sets at 90 Hz |
| `&layout=wrists` in the URL | one row | Enlarge the wrist panels during immersive camera sessions. The desktop and bench retain the row |

For a constrained link, try `--jpeg-mbps 10.5` on a 16 Mbit/s downlink. Set this below the measured link
capacity to leave space for the other traffic and short bursts. The encoder measures the two wrists plus
the larger of the two external JPEGs at the configured capture rate. It adjusts the next set between
quality 40 and your chosen quality ceiling. A lower ceiling stays fixed. The target is approximate, so
check the actual bandwidth and motion quality. The controller works once per set and never queues, retries
or skips an exposure. Use the normal fixed setting over a fast link to retain more detail.

For a real headset trial save the leader output, for example with
`tools/realtime/vr-docker.sh --task lift_tube --mode teleop 2>&1 | tee session.log`. Use the headset's
`&report=1` option. In a second terminal run `python3 "$VRLB/tools/headset_report.py" session.log`.
Look for rows with 100% running time and check the slowest panel's confirmed rate and the worst
camera's p95 completion time. Add `--csv` to see each panel's camera, ROS, leader, link and decode costs.
Where the headset supplies a [WebXR display prediction](https://www.w3.org/TR/webxr/#dom-xrframe-predicteddisplaytime),
the reader reports **predicted** separately from **done**. This estimates when the headset expects
to present the new image. Check `predictionSamples` and `pastPrediction` in the CSV. A late submission
may miss the expected display time. The virtual session has no display prediction and reports a dash.

The stage renderer uses rasterized lighting. Use `--renderer isaac` for the live scene's native RTX cameras.
The experimental `--renderer isaac-worker` uses another Kit process, a flattened stage and current body poses.
It needs additional GPU memory. See [workstation setup](README.md#two-rtx-5000-ada-cards) for two devices,
the Ada build and storage. Keep the physics card visible to CUDA and use an explicit render PCI address for EGL.
The two-card launch example assumes the GPU list and the driver's device mapping have already been verified.

```bash
export EHSBENCH_HOST_CACHE="/data/$USER/ehsbench-cache"
export CUDA_VISIBLE_DEVICES=0
export EHSBENCH_RENDER_GPU=0000:82:00.0
tools/realtime/docker.sh --render-devices
tools/realtime/docker.sh --preflight --vr-gpus 0000:41:00.0 "$EHSBENCH_RENDER_GPU"
tools/realtime/vr-docker.sh --check lift --renderer stage --p95-video-ms 70
```

The optional `--vr-gpus` check uses the UUID of the CUDA device that ran the preflight operation,
then opens an off-screen EGL context. It fails if either active device cannot be verified at its
expected PCI address. To check a single GPU, use that card's PCI address for both arguments.
Check for the physics address `0000:41:00` in preflight and `active EGL` with `0000:82:00.0` in the
camera worker's startup message and the `viewer` field. The latter uses the device attached to the
current display. A mismatched index raises an error. If this driver cannot identify the active display,
the log marks it unverified. Confirm placement with `nvidia-smi` while both processes are running.

To evaluate RTX on the second card, find the Kit graphics index with bus ID `82` in the Kit GPU table.
The examples assume index 1. Keep `CUDA_VISIBLE_DEVICES=0` in the launching shell. The worker can
select its own CUDA device by PCI address even if Kit and CUDA enumerate the cards differently.
With `--rtx-cuda-pci` it resolves the address to a UUID and requires the annotated image buffer
to be on that card. Expect `CUDA readback 00000000:82:00` in the worker log. Also verify the
graphics card in the Kit table. The two checks cover different stages of rendering.

```bash
tools/realtime/vr-docker.sh --benchmark --task lift_tube --renderer isaac-worker --render-device 1 \
    --rtx-cuda-pci 0000:82:00.0 --rtx-tiled --check-frames --profile-cameras 120 --require-realtime
tools/realtime/vr-docker.sh --check lift --browser --renderer isaac-worker --render-device 1 \
    --rtx-cuda-pci 0000:82:00.0 --rtx-tiled
```

Compare the same task with and without `--rtx-tiled`. The worker updates transforms on a flattened stage
with the physics timeline stopped. Kit waits for the current render before reading its RGBA pixels.
The camera prims, intrinsics and view resolution stay the same. Lighting, antialiasing and translucent
materials can differ from the native live scene. Profile each option on the workstation.

### Connect through an SSH laptop with the Quest on USB

Run the simulator on the GPU machine with the default loopback bindings. Use
`--mode demo` for a live scripted run. On the laptop, authorize USB debugging on
the Quest. Replace `user@gpu-host` with your usual SSH destination, then run both
commands on the laptop.

```sh
adb -d reverse tcp:8442 tcp:8442
ssh -NT -o ExitOnForwardFailure=yes -L 127.0.0.1:8442:127.0.0.1:8442 user@gpu-host
```

Keep SSH open. Visit `http://localhost:8442/cameras` in the Quest browser and
select **Enter VR**. The same URL on the laptop previews the feeds. The SSH
forward carries both the page and its WebSocket. The USB mapping connects the
headset to that laptop port. If the laptop page works and the Quest cannot
connect, check `adb -d reverse --list` and the headset's USB authorization.

Point a controller at **MENU** low on the left and pull the trigger. Choose lift,
pick and place, or open for either the tube or the bottle. Loading a new task
rebuilds the scene and pauses video for several seconds. **Next demo** changes
the layout of the current task. **Teleoperate** resets both arms to zero with the jaws closed. Wait for the starting pose before
squeezing. If a grip was held through the change, release it first. Squeeze the grip to engage that arm,
then push the stick forward to open the gripper or back to close it. Losing feedback releases both arms.
Fresh feedback and a new grip press are required before motion resumes.

When finished, exit VR and close the SSH tunnel with Ctrl+C. Remove the USB
mapping you created with `adb -d reverse --remove tcp:8442`. Closing the tunnel
leaves the remote simulation running.

## Verify the real simulation without a physical headset

The following commands use an isolated simulation container with no published ports. The first two checks
drive the controls through simulated WebSocket clients. The browser variant also needs `--prepare-browser` above.

```bash
tools/realtime/vr-docker.sh --check teleop
tools/realtime/vr-docker.sh --check lift
VR_INPUT_HZ=72 VR_BROWSER_CPUS=4,5,6,7 tools/realtime/vr-docker.sh --check lift --browser --save-frames lift1
VR_INPUT_HZ=90 VR_BROWSER_CPUS=4,5,6,7 tools/realtime/vr-docker.sh --check teleop --browser --p95-video-ms 70
VR_INPUT_HZ=90 VR_BROWSER_CPUS=4,5,6,7 tools/realtime/vr-docker.sh --check teleop --browser --cycles 10 --task open_tube
VR_INPUT_HZ=90 VR_BROWSER_CPUS=4,5,6,7 tools/realtime/vr-docker.sh --check visual --save-frames alignment1
VR_INPUT_HZ=90 VR_BROWSER_GPU=1 VR_EYE_SIZE=1440 tools/realtime/vr-docker.sh --check teleop --browser
VR_INPUT_HZ=90 VR_BROWSER_GPU=1 VR_EYE_SIZE=1440 tools/realtime/vr-docker.sh --check latency
tools/realtime/vr-docker.sh --check switch --browser
tools/realtime/vr-docker.sh --check demo --task pick_place_bottle --browser
VR_DOWN_MBPS=100 VR_RTT_MS=10 tools/realtime/vr-docker.sh --check teleop --browser
VR_DOWN_MBPS=30 VR_RTT_MS=10 VR_STALL_MS=600 VR_INPUT_HZ=90 VR_BROWSER_CPUS=4,5,6,7 \
    tools/realtime/vr-docker.sh --check teleop --cycles 4 --browser --save-frames recovery1
```

For teleoperation and lift with `--browser`, the test drives virtual grip poses in Chromium. The WebXR client
transforms and sends controller input through its ordinary code. A separate protocol observer receives images
and state. The teleoperation test requires movement of both arms and grippers and a top → side → top cycle.
Use `--cycles 10` for one minute of continuous two-arm control and 20 camera switches. Each cycle takes
six seconds. Choose a task long enough for the requested motion. Only the `teleop` check accepts `--cycles`.
For the 120 s `open_tube` episode, `--cycles 19` leaves time to start and finish the trial.

The right-hand lift replays hand poses derived from a successful seed-zero reference. It uses the running leader's
IK, ROS control path, ordinary follower and task score. It requires a measured 15 cm rise. The hand trajectory
does not use image perception. During demo and switch checks the browser observes the live policy.

The separate `visual` check uses the same seed-zero approach and final lift with a 5 mm horizontal error
injected into the virtual hand. It pauses above the tube and uses the right wrist texture from confirmed
WebGL draws to correct the approach. A red-cap detector compares the centroid with the expected position
in this specific view. The controller uses the measured pixel displacement for small hand motions near
that hover. It must bring the error below two pixels in three separate exposures before descending.
The test discards a trial after five seconds without alignment. It needs the calibrated 640×480
right wrist and the seed-zero tube. It checks for red contrast relative to local brightness to
include the shaded edge of the cap in RTX. The stage renderer is the recommended setting. The
experimental tiled RTX worker also completed the lift on the development GPU, with lower rates.
This detector runs only in the virtual operator test. Live headset operation and the task policy
use their original controls.

To vary the direction and size of the error for this check only, set `VR_VISUAL_BIAS_MM=x,y`.
For example, try `VR_VISUAL_BIAS_MM=-6,8 tools/realtime/vr-docker.sh --check visual --p95-video-ms 70`.
The default is `3,-4`. Use a displacement of 4 to 10 mm. It should be clearly visible in the wrist
image and stay within the local calibration. The page receives the perturbed hand trajectory.
It does not receive the offset or the tube position. Inspect `browser.alignment.biasMm` in the result.

The `latency` check starts the browser automatically. With both hands held steady it closes and reopens
both grippers 24 times. The 2.019 s spacing samples different phases of the 30 Hz and 50 Hz loops. The
ordinary controller button ends this probe by discarding the trial. No object lift is expected. Each pulse
must have a separate baseline and its own measured command, joint motion and confirmed right wrist view.
For this test only, `--save-frames` includes `gripper.csv` with the synthetic right gripper target and
measured position. Each trial includes the onset in server milliseconds and the observed range of motion
over the preceding 300 ms. Check that the baseline motion is small compared to the 0.1 mm threshold.
The test fails if any of those is missing. Read `packet_gaps.grip_trials.intervals` for the median, p95
and extremes, and `events` for individual timings. All durations start at the simulated thumbstick onset.
A confirmed frame is the first completed wrist view captured after a measured joint response. It does
not establish when the fingers became perceptibly different to a human.

To verify actual image motion with the default stage renderer and fixed JPEG quality, record the pulse test.
Run the pixel check in a Python environment with NumPy and Pillow. Add `--camera-hz 8`, 15, 20, 24 or 30
to the launcher and give each recording a distinct name to compare camera rates. The extra time between
pulses provides a 500 ms pixel baseline for at least three exposures at 8 Hz. Older 1.719 s recordings
use their original 300 ms pixel baseline. Both use the previous 300 ms of measured joint positions.

```bash
VR_INPUT_HZ=90 VR_BROWSER_CPUS=4,5,6,7 tools/realtime/vr-docker.sh --check latency --save-frames pulse90
python3 tools/realtime/vr_wrist.py "${EHSBENCH_HOST_CACHE:-.cache}/vr-check/pulse90.zip"
```

For each pulse, the check finds the first confirmed right wrist image where both fingertip edges have
moved inward by at least one pixel from their settled positions. It requires the observer's original
JPEG for every confirmed frame in the trial. The `sequence_delta` compares the first image with visible
movement against the first capture after measured joint motion. This test uses the fixed seed-zero home
pose, the original camera calibration and the virtual headset's shared host clock.

`VR_INPUT_HZ` defaults to 72. `VR_EYE_SIZE` controls the virtual eye buffer dimensions, 384 pixels square by
default for software WebGL. `VR_BROWSER_CPUS` accepts a comma-separated list of available CPU numbers. In an
Isaac check it applies only to the browser helper. In a CPU-only video benchmark it binds the whole test container.
Set `VR_BROWSER_GPU=1` in a GPU check to draw the virtual stereo scene in headless Chromium using ANGLE and EGL.
Confirm the device name under `browser.renderer`. This adds work to the workstation GPU, unlike a separate
headset. It has no effect on the CPU-only `--video-bench` command or a live headset.
Try `VR_SYNC_PANELS=0` to compare independent display, or `VR_RTT_MS` and `VR_DOWN_MBPS` to emulate a link.
With a positive `VR_DOWN_MBPS`, set `VR_STALL_MS` between 1 and 1000 to pause browser downlink traffic
four seconds after the first running status. The uplink and separate observer stay connected. Under
`browser.downlink_pause.panels`, `completion_gap_ms` spans the interruption. After traffic resumes,
`first_completion_ms` measures time to any completed image and `first_new_exposure_ms` measures time to
one captured after resumption. Also check `maxOldestVisibleMs` for the worst age of a held frame.
Use `VR_HEADSET_REPORT=1` in a browser check to include the video overlay and send reports to the host.
Use `VR_WRIST_LAYOUT=1` in the same check or `--wrist-layout` with `--video-bench --xr` to test the larger panels.
Use `VR_INPUT_HZ=90` to exercise three-refresh scheduling. Compare with `VR_VIDEO_CADENCE=0` to
disable that hold. The CPU benchmark accepts `--cadence` and `--no-cadence` with `--input-hz 90 --xr`.
The report includes `cadenceWaits`.
These options affect the test browser. They do not change the camera calibration or production server.

Add `--p95-video-ms 70` to an Isaac `--check` to enable the browser and enforce the latency goal on each
screen. This requires measured WebGL completions at 95% or more of the lower of the requested camera
and streaming rates, and a p95 capture-to-completion time of at most 70 ms. The Isaac check uses the
local browser time origin. The synthetic `--video-bench` check uses the page's round-trip clock estimate.
Leave this option out to measure slower links and experimental renderers without a latency limit.

Read the JSON line beginning with `EHSBench VR check`. Keep these measurements separate.

| Metric | Meaning |
| --- | --- |
| `pose_hz`, `follower_hz`, `controller_hz`, `state_hz` | Completed physics poses, ROS joint updates, controller input and received state |
| `physics_steps`, `physics_dt`, `physics_hz`, `active_realtime_factor` | Isaac's step counter and time step, measured steps per active second, and corresponding speed |
| `ros_camera_hz`, `panel_hz` | Four camera rates and three WebSocket rates over each observer's entire interval |
| `ros_active_hz`, `panel_active_hz` | Rates over the intersection with the simulator's active pose interval. The simulator can hold a final pose while confirming success |
| `video.*.distinct_hz` | Distinct full decoded RGB images per active second, independently of changing JPEG tags. A stationary view can yield identical pixels |
| `video.*.p95_age_ms`, `ready_to_client` | Snapshot to WebSocket receipt, and JPEG-ready to WebSocket receipt, respectively |
| `synchronization` | Complete and incomplete three-panel sets matched by exposure time and sequence, with arrival skew |
| `browser.panels` | New textures drawn once per exposure, capture through draw submission, and capture through first observed WebGL fence completion |
| `browser.panels[*].sameHost` | Independent capture-to-arrival, draw and fence times on the shared host clock. Includes the signed error range for the browser's clock estimate |
| `browser.startup` | First stereo frame completion time and pre-measurement panel activity, including any early delays during connection and scene setup |
| `browser.alignment.observations` | Confirmed right wrist sequence, measured cap center and error in pixels, virtual hand correction in mm and capture-to-fence age for each visual alignment decision |
| `browser.panels[*].distinctFps` | Lower bound on distinct confirmed RGB images per active second. The test joins browser events to the separate observer by panel, stream and sequence. Unmatched images do not contribute |
| `browser.p95OldestVisibleMs`, `browser.alignedFraction` | Oldest visible image age and simultaneous-panel fraction sampled at every all-panel refresh |
| `packet_gaps.grip_response` | One lift onset, from virtual thumbstick movement to a 0.1 mm change in the right gripper target and measured position, then the next corresponding wrist capture, draw and confirmation |

The exposure clock starts before reading the poses or invoking native rendering. The source interval comes from
completed simulation steps, independently of packet arrivals. A missing first or last packet cannot shorten it.
The optional browser measurements estimate the clock offset using round trips to the server. The grip-to-draw
interval uses the browser clock at both ends. Completion includes polling delay. Physical controller tracking,
the headset compositor and scanout require separate hardware validation.

Use `--save-frames NAME` only in a check. After timing it writes `vr-check/NAME.zip` under the host cache with
the received JPEGs, a per-image `index.csv` and `metrics.json`. With `--browser`, `browser.csv` records age at
browser receipt, decode, draw submission and WebGL completion for each confirmed image. The
`refresh` column gives the render callback number of its first draw. Compare successive
rows on the same panel to count refreshes between updates. Join on
`panel,stream,sequence` to compare with the separate packet observer. One observer may have joined later
or dropped different images. Use a new name for every run. No live operator recording is enabled.

For the local Chromium checks only, subtract `clock_bias_ms` from a reported age in `browser.csv` to recover
the age on the host time base. Check `browser.wallClockResidualMs` near zero at both ends of the run. The
test uses Chromium's performance time origin and Isaac's capture stamp on the same system. A headset on
another device needs clock probes. Its estimate can be biased when one direction is congested.

## Check simulation headroom

```bash
tools/realtime/vr-docker.sh --benchmark --task lift_tube --check-frames --require-realtime \
    --save-commands .cache/lift-policy.npz --save-timing .cache/lift-timing.npz
tools/realtime/vr-docker.sh --benchmark --task lift_tube --pace --check-frames --require-realtime \
    --reference-commands .cache/lift-policy.npz --profile-cameras 120
```

These run a live policy without ROS transport. Unpaced `realtime_factor` measures throughput. A paced run sleeps
when ahead, so look at `work_factor`, `max_lag_ms`, `missed_sets` and gaps. The check verifies eight physics steps
per action. A reference file is compared only after live decisions have been made. `--profile-cameras` runs after
timing, re-rendering distinct saved poses with the simulator idle. Only the live section counts towards real-time
performance. Repeat for `lift_bottle`, `pick_place_tube`, `pick_place_bottle`, `open_tube` and `open_bottle`.
