# Four-camera VR results

These measurements used one RTX 5060 with 8 GB, a Ryzen 7 5700X, Ubuntu 24.04 and
`isaaclab_arena:a72262a0f1` on December 16, 2026. See [the camera guide](VR_VIDEO.md)
for the launch commands and [simulation validation](RESULTS.md) for the underlying accelerator.

Use **the independent stage renderer, 30 Hz capture, 30 FPS per displayed panel and JPEG quality 80**
for local teleoperation. The cameras are top, side and both wrists. The operator sees one external
view and both wrists. The 50 Hz leader still handles commands and state. Each 30 Hz robot command
takes eight physics steps at 240 Hz with the original 192 position iterations and one velocity iteration.
The renderer consumes the resulting poses and never advances physics.

## Why the leader stopped at 25 FPS

The first rows use the same real Isaac teleoperation check, both virtual hand controllers at 72 Hz
and a WebSocket observer on loopback. Rates span the full observer interval, about 8.2 seconds.
A small discrepancy between ROS and socket rates comes from independent start and end times.

| Live test | Slowest of four ROS feeds | Slowest of three WebSocket panels |
| --- | ---: | ---: |
| Original defaults, 8 Hz | 8.04 | 8.05 |
| Original leader with 30 Hz capture | 30.09 | 25.01 |
| Independent video sender and 30 Hz capture | 29.98 | 30.03 |
| New stack, 30 Hz capture and 20 FPS forwarding | 29.85 | 19.98 |

The old sender rounded each 33.3 ms wait up to the next 20 ms control tick. The video thread now
reacts to incoming frames and accumulated deadlines. It takes matching camera sets together, waits
at most 2 ms for a partial set and replaces pending work when the sender falls behind. The ROS queue
holds one image per topic. An acknowledging browser can have two outstanding JPEGs and one newer
pending image per screen. The page keeps one decode in flight and one pending replacement per panel.
Switching views invalidates any late decode. No test adds interpolated pictures or replays held textures.

## CPU-only rate sweep

The synthetic source draws a moving dot and an exposure number in each of four 640×480
images before JPEG encoding. Each row covers 20 s. An observer decodes each received
picture and hashes its pixels after measurement. The first two comparisons use the same
four CPU numbers, 90 Hz simulated input, ROS 2 and a TLS WebSocket. Ages run from
the start of drawing the pictures to receipt at the observer. The last two columns
come from a separate run of the stereo WebXR application in the CPU-only Docker launcher.
They use the slowest panel and highest p95 as reported by the browser.

| Source FPS | Original FPS | New FPS | Original p95 age ms | New p95 age ms | Stereo confirmed FPS | Stereo p95 completion ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 8 | 26.23 | 14.09 | 8.00 | 31.96 |
| 15 | 15 | 15 | 24.06 | 14.29 | 15.00 | 26.09 |
| 20 | 20 | 20 | 23.20 | 13.45 | 19.95 | 29.82 |
| 24 | 24 | 24 | 24.97 | 13.29 | 24.00 | 30.69 |
| 30 | 25 | 30 | 45.31 | 13.01 | 30.00 | 31.25 |
| 60 | 25 | 30 | 25.30 | 29.56 | 30.00 | 31.37 |

The forwarding limit was 30 FPS. At 30 Hz the direct operator feed went from 500 to 600
distinct pictures on each screen. The worst p95 interval between arrivals fell from 45.92
to 36.75 ms. Generating and encoding all four pictures took 6.43 ms at p95. Publishing
all four took 0.44 ms at p95. Input and state stayed at 90 and 50 Hz. The first original
leader attempt timed out at the initial WebSocket handshake, before measurement.

In the separate browser sweep, the observer received 7,620 distinct pictures. The browser
confirmed all 7,617 arrivals in its sample windows. The 20 FPS window included 399 per panel.
The two runs used different containers and should be compared within their columns. For
example, generating and encoding all four inputs took 2.90 ms at p95 for the 30 Hz stereo test.

Raising the forwarding limit to 60 FPS for one more 60 Hz source test delivered 1,200 unique
images to the observer per panel. The browser confirmed 1,199 per panel at 59.93 FPS, with
31.04 ms p95 completion and 89.92 Hz scene rendering. One arrival per panel was replaced
before drawing. The simulator still takes at most one exposure per control tick.

The 60-to-30 row exposed an occasional delay when the timer chose an intermediate picture
just before a replacement arrived. The final sender detects two exposures per update over
the last 16 arrival intervals. If the current picture arrived over a quarter-period before
the deadline, it can wait up to 8 ms for the next one. It still advances the original clock.
This rule is inactive for a 30 Hz source forwarded at 30 FPS.

Four 10 s repeats with exact 60-to-30 and four with 30-to-15 showed little difference.
Across the repeats, the worst per-panel p95 age at the observer ranged from 13.4 to 13.8 ms.
To force the relative timing to change, the next four 20 s tests used 59.95 and 60.05 FPS
sources. With each source the slowest screen sustained 29.99 FPS through WebGL completion.

| Source FPS | p95 completion before → after | Draw jitter before → after | Longest gap before → after |
| --- | ---: | ---: | ---: |
| 59.95 | 43.60 → 35.21 ms | 5.01 → 5.07 ms | 46.3 → 53.8 ms |
| 60.05 | 44.59 → 37.26 ms | 3.12 → 3.97 ms | 49.7 → 45.8 ms |

## Real manipulation with four cameras

These checks ran the seed-zero policy on live observations without ROS. Each independent run made
its own decisions. The harness compared all 14 joint targets with the reference commands **after**
each run. All six tasks succeeded in each pass. All 7,549 commands matched exactly, yielding 60,392
physics steps and 30,196 full-resolution JPEGs per pass. No submitted set was lost in either pass.
Each set contains four calibrated 640×480 views.

| Task | Commands | Unpaced speed | Sets/s unpaced | Work capacity paced | Sets/s paced | p95 ready ms | Longest gap ms | Max lag ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lift tube | 390 | 1.202× | 36.05 | 1.252× | 29.98 | 5.25 | 42.9 | 4.7 |
| Lift bottle | 599 | 1.114× | 33.41 | 1.139× | 29.99 | 5.13 | 41.5 | 6.3 |
| Place tube | 742 | 1.142× | 34.26 | 1.204× | 29.99 | 5.52 | 44.0 | 7.0 |
| Place bottle | 772 | 1.165× | 34.93 | 1.202× | 29.99 | 5.39 | 42.7 | 5.2 |
| Open bottle | 1,966 | 1.144× | 34.31 | 1.188× | 30.00 | 5.87 | 83.3 | **42.1** |
| Open tube | 3,080 | 1.124× | 33.72 | 1.174× | 30.00 | 6.11 | 71.5 | **34.4** |

Unpaced throughput was 251.63 simulated seconds in 221.13 seconds, or 1.138×. Paced runs sleep when
ahead. They consumed 251.65 wall seconds (0.99991× overall) with 1.185× work capacity excluding sleep.
The ready time, gap and lag columns are from the paced run. The lag is cumulative delay relative to
the command schedule. **Four of six passed the strict paced check.** Both opening tasks fell more
than one command behind at least once. There were three gaps over 50 ms in 7,543 set intervals.
A CPU-only replay on the matching observations took 44.2 ms in the bottle policy at command 325
and 33.3 ms in the tube policy at command 496. The longest camera gaps occurred at those same
commands. The camera branch leaves that decision logic, the solver and the task scores unchanged.

A full repeat produced the same commands and counts. The unpaced rate was 1.135× overall,
ranging from 1.114× to 1.197× by task. Paced work capacity was again 1.185× and the wall-clock
ratio was 0.99992×. In 96 of 7,549 commands the work itself exceeded 33.33 ms. Three camera gaps
exceeded 50 ms at the same commands as in the first pass. The worst lag for bottle opening was
42.4 ms and for tube opening it was 34.3 ms. Both passes used the original deadline.

## Browser delivery during all six tasks

The independent stage worker, ROS 2, leader, TLS WebSockets and the actual WebXR page ran together.
Playwright provided a virtual WebXR session with two 384×384 eye buffers, software WebGL and 72 Hz
refresh. The camera textures remained 640×480. The policy drove the arms. A second protocol observer
recorded the original JPEGs. The times below use the shared host clock. Each percentile is the worst
per-panel p95 and the frame rate is the slowest panel. The final column shows unique decoded RGB
images among confirmed views on the external, left wrist and right wrist panels in that order.

| Task | Control Hz | Scene Hz | Draw FPS | Arrival ms | Draw ms | Completion ms | Longest draw gap ms | Distinct RGB counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Lift tube | 29.97 | 71.95 | 29.98 | 10.4 | 27.6 | 38.5 | 43.9 | 368 / 368 / 368 |
| Lift bottle | 29.99 | 72.00 | 29.99 | 10.2 | 27.8 | 38.7 | 54.7 | 580 / 579 / 582 |
| Place tube | 29.98 | 71.99 | 29.99 | 11.2 | 28.9 | 39.8 | 61.6 | 720 / 322 / 720 |
| Place bottle | 29.98 | 71.98 | 29.91 | 10.6 | 27.9 | 38.9 | 67.4 | 681 / 628 / 745 |
| Open bottle | 30.00 | 72.00 | 29.98 | 10.8 | 28.3 | 39.1 | 84.1 | 1,865 / 1,942 / 1,938 |
| Open tube | 30.00 | 71.96 | 29.98 | 13.1 | 29.3 | 40.2 | 68.9 | 3,061 / 3,061 / 3,061 |

All six passed `--p95-video-ms 70`. The browser recorded 22,298 arrivals and 22,289 completed
images in the active measurement windows. Nine were superseded before drawing. There were zero
repeated or reversed source sequences, decode errors, skipped fences or missing observer matches.
Across separate per-task and per-screen RGB hashes, 21,589 images were distinct. A stationary view
can yield the same pixels on independent exposures. For example, the left wrist during tube placement
had 322 distinct images in 720 draws (13.4 distinct images/s). Every confirmed image in open tube
was distinct. Across the six runs the paced simulation achieved 0.99974×.

The slowest per-panel p95s across these tasks were 8.3 ms to render and compress, 2.34 ms for
ROS, 2.74 ms at the leader, 2.82 ms for WebSocket delivery and browser dispatch, 4.3 ms to decode
and 16.1 ms from decode through draw submission. These individual percentiles do not add up to
an end-to-end percentile. On refreshes showing all three views, p95 age of the oldest visible
image was 44.1–45.4 ms. The largest gap between draws remains visible in the table.

The browser measures from entry into the active interval through the simulator's last pose plus
one control period. Initial stereo rendering took 214–237 ms. Loading a page during a demo can miss
the beginning. Idle previews, startup and the final frozen pose during success confirmation are
separate from active FPS. Whole-observer rates and startup counters are retained in the reports.
Completion is the first nonblocking WebGL fence observation after drawing both eyes. This includes
polling delay. The headset compositor, physical tracking and panel scanout remain unmeasured.
The live reader has a separate column for the [WebXR runtime's expected display time](https://www.w3.org/TR/webxr/#dom-xrframe-predicteddisplaytime)
when the device supplies one. The virtual sessions supply no prediction. All reported completion
numbers below come from actual WebGL fences.

### Repeat at 90 Hz

This repeat used the shared-memory browser configuration described below. All six tasks passed.
There were 22,314 arrivals and 22,311 completed views with 21,615 distinct decoded images. Three
arrivals were superseded before draw. There were no unmatched completions, duplicate sequences,
skipped fences or decode errors. All refreshes with three visible panels agreed on capture time.
The simulation ran at 0.99973× across the six tasks. Startup took 167–231 ms.

| Task | Physics Hz | Scene Hz | Draw FPS | Draw jitter ms | p95 completion ms | Max draw gap ms | Distinct RGB counts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Lift tube | 239.76 | 90.08 | 29.955 | 3.06 | 33.58 | 45.1 | 369 / 369 / 369 |
| Lift bottle | 239.89 | 89.98 | 29.970 | 1.59 | 30.20 | 45.2 | 580 / 578 / 581 |
| Place tube | 239.86 | 90.02 | 29.973 | 1.52 | 31.24 | 45.3 | 720 / 322 / 720 |
| Place bottle | 239.88 | 90.02 | 29.967 | 1.09 | 31.47 | 45.4 | 685 / 630 / 747 |
| Open bottle | 239.97 | 89.99 | 29.979 | 2.27 | 30.92 | 88.4 | 1,865 / 1,944 / 1,941 |
| Open tube | 239.98 | 90.01 | 29.999 | 5.31 | 35.34 | 67.4 | 3,065 / 3,065 / 3,065 |

Jitter is the standard deviation of intervals between new draws. The largest gap in bottle opening
exceeds 70 ms even though the images that reached the page were recent. Use both measurements.

### Simultaneous viewers

During a separate bottle opening, two additional desktop viewers joined the stereo browser and
packet observer on loopback. The stereo client completed all 5,838 arrivals at 30.00 FPS per
panel with 38.37 ms p95 completion, 90.00 Hz scene rendering and 239.97 Hz physics.
The longest draw gap was 99.9 ms at policy command 325.

The first desktop script found the camera panels but timed out on the hidden return link.
On a narrow display the link is under **Controls**. The second desktop viewer followed that
route from the original 3D spectator to the three panels and back in the same running task.
Over six seconds in camera view the desktop drew 29.98 FPS per panel and a 60.1 Hz scene.
The large 3D view ran slowly at 3.6 FPS on this separate software renderer. The camera layout
skipped the mesh download. The regression test checks both directions on a 640×360 page.

## Exercising the operator path

The control tests move two simulated WebXR hands through the ordinary client and leader IK.
Each test starts with an idle scene. The operator tests intentionally discard at the end, except
for the lift tests, which require an actual success score and a measured 15 cm rise.

In a 116.2 second run with both virtual hands moving at 89.87 Hz, the robot completed 3,486
commands and 27,888 physics steps. The measured rates were 30.000 Hz and 240.000 Hz respectively.
State delivery was 50.00 Hz. Each wrist showed 3,479 distinct images at 29.97 FPS. The external view
showed 3,478 distinct images and switched 38 times. All three panels agreed on exposure time in
99.99% of refreshes with a complete set. The page received 10,446 pictures and superseded nine
before drawing. The slowest per-panel p95 was 25.1 ms to draw and 33.3 ms to observed completion.
The peak completion age was 52.9 ms. One gap between successive draws reached 70.7 ms.
A separate live task change from teleoperation to the bottle demo completed with 386 confirmed
images per panel and 38.8 ms p95 to completion.

A second 116.2 s run included the live timing overlay and five-second headset reports.
The scene and input each averaged 89.97 Hz, with 50.00 Hz state and 240.006 Hz physics.
All 10,449 incoming views reached a WebGL fence. Each wrist had 3,483 distinct images.
The center had 3,482 distinct images in 3,483 draws across 38 switches. Each ran at 30.00 FPS.
All sampled refreshes with three visible images agreed on exposure time. The worst panel p95 was
26.4 ms to draw and 34.6 ms to completion. The longest draw gap was 52.9 ms. The oldest visible
image at any refresh was 63.0 ms old. A prior attempt failed during the initial TLS handshake.
The simulation test now permits one bounded retry before sending input.

### Spacing images on a 90 Hz headset

At a stable 90 Hz, 30 FPS can put a new texture on every third refresh. If an exposure is
ready a little early it can instead be shown for two refreshes and the next one for four.
The default 90 Hz camera view can hold a complete early set for one refresh if it is
under 17 ms old and follows the preceding exposure. It adds no new queue. Use `&cadence=0`
for immediate draw. The 72 and 90 Hz manipulation tables above predate this change.

Two 116 s trials used 38 view switches each, stereo rendering, the overlay and headset reports.
The browser recorded the refresh number of every newly confirmed image.
The table uses the left wrist to keep camera switches separate. The right wrist had the
same fractions. The phase between the two clocks can vary between trials.

| Mode | Exactly three refreshes | Draw jitter ms | Mean completion ms | p95 completion ms | Worst completion ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate | 2,551 / 3,484 (73.22%) | 5.69 | 28.05 | 34.46 | 51.90 |
| Hold early sets | 3,459 / 3,482 (99.34%) | 1.22 | 32.72 | 35.79 | 54.13 |

In the latter trial three center-panel updates were lost on camera switches. All wrist
updates arrived. The leader now retains the next view if the switch happens partway through
a synchronized ROS set, the exposure is newer than the previous view, and it arrived within
the last 8 ms at 30 FPS. This comparison uses the ROS stamp and the local receipt time.

The next trial completed all 38 switches without a skipped set at a switch. The page reported
10,452 arrivals and 10,449 completed views before the measurement ended. Each panel had 3,483
distinct confirmed RGB images at 30.00 FPS. On each, 3,447 of 3,482 intervals (98.99%) lasted
three refreshes. Worst jitter was 1.53 ms and p95 completion was 36.31 ms. The worst draw gap
was 58.2 ms. Simulated physics ran at 239.998 Hz and input at 89.96 Hz.

To check the effect of phase independently of robot motion, a loopback replay used
successive sets from the tube-opening recording. The test assigned new timestamps 8 ms
before sending the JPEGs directly through the production WebSocket server. The source
period was 33.333 ms plus or minus 0.0103 ms. This moves the source relative to 90 Hz
rendering by a full refresh over each 36 s run. This check excludes Isaac and ROS.

| Source period | Early hold | Exactly three refreshes | Draw jitter ms | Mean completion ms | p95 completion ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Longer | Off | 93.97% | 2.72 | 28.52 | 33.62 |
| Longer | On | 99.72% | 0.78 | 29.91 | 34.87 |
| Shorter | On | 99.91% | 0.60 | 33.21 | 38.18 |
| Shorter | Off | 94.16% | 2.67 | 28.55 | 33.67 |

The left wrist showed more consistent spacing in both directions. The cost at p95 was
1.25 and 4.51 ms respectively.

### Input and visual feedback

A separate probe closed and reopened the grippers 24 times per input rate. A second analysis
of the original wrist JPEGs checked that both inner edges moved toward each other by at least
one pixel. All 48 responses occurred on exactly the same sequence as the first confirmed frame
after 0.1 mm of measured right gripper movement. No trial had visible baseline movement in
the preceding 300 ms. The table gives p95 values in milliseconds. The last column starts at
the camera snapshot. All the other latency columns start at the virtual thumbstick onset.

| Input Hz | ROS target | Joint motion | Capture | Visible draw | Visible completion | Camera to completion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 71.94 | 21.4 | 68.7 | 68.9 | 98.3 | 109.1 | 39.2 |
| 89.92 | 20.0 | 73.6 | 73.7 | 91.8 | 100.0 | 35.8 |

The **visual** check introduced a 5 mm error into the simulated right hand during the approach.
Only the red cap in the confirmed wrist texture guided the small corrections above the tube.
The approach and final lift followed a recorded seed-zero hand trajectory. On an emulated 30 Mbit/s
link with a 10 ms round trip, the error went from 24.96 to 0.95 pixels and the tube rose 15.24 cm.
The 90 Hz stereo browser completed all 457 exposures per displayed panel. The same test passed
on a 16 Mbit/s link with the optional payload target, ending at 0.63 pixels and 15.26 cm.

### Sharing the simulation GPU with a virtual headset

A second set of tests rendered both 1440×1440 eyes with Chromium's ANGLE EGL backend on the
same RTX 5060 as Isaac. The WebGL device string confirmed the hardware. This puts additional
work on the simulation GPU. A physical Quest draws on its own device.

| Test | Physics Hz | Speed | Scene Hz | Slowest draw FPS | p95 completion ms | Confirmed views | Distinct RGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Two-arm teleoperation | 240.14 | 1.0006× | 89.86 | 29.80 | 35.6 | 728 | 728 |
| Wrist-guided lift | 239.16 | 0.9965× | 89.97 | 29.88 | 33.2 | 1,359 | 1,353 |
| Open tube | 239.04 | 0.9960× | 89.88 | 29.88 | 34.7 | 9,171 | 9,171 |

The last two tests were slightly below real time. All three met the video rate and latency thresholds.

Profiling exposed occasional 25 ms pauses allocating image buffers under the container's `/tmp`.
When at least 512 MiB is free on a writable `/dev/shm`, the test browser now uses shared memory.
In a repeat of open tube, the maximum completion age fell from 51.5 to 37.5 ms and the longest
draw gap from 78.0 to 66.9 ms. All 9,174 confirmed RGB images were distinct. The simulation
still ran at 0.9960×. The teleoperation repeat ran at 1.0004× with 29.98 FPS and 28.4 ms p95.
The wrist-guided repeat ran at 0.9891× with 29.66 FPS and 33.5 ms p95.

We also used two 1024×1024 eyes on the same GPU, with Chromium bound to four CPU numbers,
the 90 Hz session and the option to hold early sets. The tube-opening repeat reached 0.9960×,
29.88 FPS and 38.0 ms p95. All 9,168 completed RGB images were distinct. The wrist-guided
lift ran at 0.9955×, 29.84 FPS and 36.9 ms p95. The correction brought the cap to within
1.03 pixels of the target and the tube rose 15.03 cm.

The 24-pulse test on this hardware reached 30.00 FPS on all three screens with every one
of the 1,296 successive draw intervals per screen exactly three refreshes long. The worst
panel p95 completion age was 35.14 ms. The wrist pixel check found the first visible closure
on the expected sequence in all 24 trials, with 100.6 ms p95 from stick onset to completion.

Reducing this shared-GPU tube-opening test to 72 Hz with the same eye dimensions produced
0.9960×, 29.88 FPS, 40.53 ms p95 and 6.85 ms jitter. The 90 Hz run had 2.08 ms jitter.
Both completed all 3,080 steps. Both accumulated about 0.41 s of wall-clock drift across the
102.67 s simulation. Reducing the virtual headset refresh rate did not recover that time.
For representative local checks put the test browser on the CPU. For headset use let
the headset draw its own two views.

## Constrained links

The browser used a loopback proxy that added 10 ms round-trip time and limited downlink
serialization. ROS, simulation and the separate protocol observer stayed on the host. This measures
TCP queuing under controlled load. Real wireless jitter and packet loss can differ. The table uses
the slowest active browser panel, worst per-panel p95 and the combined JPEG payload offered to
the direct observer. Payload excludes state, transport and other overhead.

| Task and link | JPEG setting | Offered Mbit/s | Draw FPS | p95 completion ms | Max completion ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Tube placement at 30 Mbit/s | Quality 80 | 16.32 | 29.88 | 57.1 | 67.9 |
| Tube placement at 16 Mbit/s | Quality 80 | 16.31 | 28.42 | **124.3** | 135.9 |
| Tube placement at 16 Mbit/s | Target 10.5 Mbit/s | 9.63 | 29.97 | 60.0 | 63.1 |
| Two-arm teleoperation at 16 Mbit/s | Target 10.5 Mbit/s | 9.39 | 30.07 | 59.7 | 68.3 |
| Wrist-guided lift at 16 Mbit/s | Target 10.5 Mbit/s | 8.93 | 29.94 | 59.3 | 76.9 |

The overloaded quality-80 test failed and skipped 36–37 deliveries per panel. The 10.5 Mbit/s
setting avoids sending that excess. It counts both wrists plus the larger external frame, adjusts
the next JPEG set and uses optimized Huffman tables. It has no feedback about the actual network.
Across 356 fixed test images this raised average PSNR against the raw renderer from 38.76 to
39.35 dB at the same requested payload, with the sampled payload falling from 10.83 to 10.48
Mbit/s. Changing quality can alter decoded pixels on an otherwise stationary view. Use fixed
quality when comparing image identity.

A repeat of the constrained wrist-guided lift completed at 29.94 FPS on the slowest panel,
8.92 Mbit/s JPEG payload, 59.04 ms p95 and 61.78 ms maximum completion age. The final
alignment error was 0.63 pixels. The tube rose 15.26 cm.

### Pausing video while the hands keep moving

In a separate 20 s transport test, a recorded placement supplied 30 FPS images with new timestamps.
The 30 Mbit/s link had 10 ms round-trip delay and 12 downlink pauses of 55–600 ms.
Immediately acknowledging delayed images and giving newer ones up to 50 ms to replace them
reduced completions older than 70 ms from 80 to 17 and those older than 100 ms from 57 to four.
The number of completed views fell from 1,657 to 1,608 as the page discarded obsolete images.
Peak age of a newly completed image fell from 631 to 111 ms. The last image already on screen
could still be 669 ms old during the longest outage. An amber border warns the operator after
500 ms. The test used previously recorded JPEGs and contributes no simulated camera throughput.

The live tests paused only the browser downlink four seconds into a two-arm teleoperation check.
Both ran with 90 Hz virtual refresh, a 30 Mbit/s downlink and 10 ms round-trip delay.
Each panel's first completion after resumption used a picture captured during or after the pause.
The last column requires all panels to show pictures captured **after** the link returned.

| Pause | Physics Hz | Slowest FPS | p95 completion ms | Oldest held image ms | Longest completion gap ms | All new views by ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 ms | 240.03 | 29.09 | 49.1 | 307.5 | 277.6 | 82.4 |
| 600 ms | 240.03 | 29.22 | 51.1 | 706.7 | 677.8 | 86.7 |

The 200 ms pause was in an 8.2 s test and the 600 ms pause in a 26.2 s test. The rates include
the interruption. There were 710 and 2,296 distinct completed views respectively.

## Rendering and transfer costs

On 89 snapshots across all six scenes, the average of the six median isolated render and JPEG
times fell from 5.08 to 3.76 ms per four-camera set. Availability of the GPU to the renderer
can be very different during simulation. The two-thread BGRA JPEG encoder alone took 1.30 ms
per set versus 3.01 ms with serial Pillow on the same frames. Decoded pixels were identical
in that codec comparison. With geometry culling and atlas changes, 294 of 356 complete renderer
outputs were byte identical. The largest per-image mean absolute channel error was 0.00073 out
of 255, with a worst channel difference of 4. The scene export comparison preserved the spectator
geometry, textures and pose payloads byte for byte. The leader now defers the 130–148 ms scene
compression cost until a client requests the 3D mesh.

All RTX comparisons used the same successful 390-command tube lift. The live and idle columns
refer to complete four-camera sets per second. The idle test re-rendered saved poses after timing.
The p95 age ends at the camera worker, before ROS and the browser.

| Renderer | Simulation speed | Live | Idle | p95 age ms | Missed sets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native synchronous Isaac RTX | 0.463× | 13.89 | — | 58.8 | 0 |
| Independent RTX before codec update | 0.726× | 20.51 | 23.88 | 90.6 | 22 |
| Independent RTX, separate products | 0.717× | 21.03 | 29.07 | 52.6 | 8 |
| Independent RTX, tiled | 0.800× | 23.86 | 44.42 | 38.1 | 2 |
| Experimental tiled with lower retracing | 0.848× | 25.22 | 48.71 | 36.0 | 3 |
| Independent stage | 1.202× | 36.05 | 175.39 | 6.2 | 0 |

The tiled option keeps full-sized views. With the synchronized Replicator step, the tested moving
wrist followed the current pose on 66 of 66 large changes in each of two shuffled passes.
The faster retracing setting did not reach real time and remains outside the production path.
A separate minimal shading test obscured the holes in the tube rack. Its high isolated throughput
was unsuitable for manipulation. Use the stage backend first on the Ada workstation, then compare
the optional tiled worker on the rendering card. No dual-GPU speedup or physical headset result
is assumed.

On the single RTX 5060, the CUDA and active EGL preflight checks identified the requested PCI
address and rejected a missing second device. An RTX worker run selected the CUDA image device
by PCI address and verified its buffer UUID. It matched all 390 commands at 0.802× with 23.67
sets/s and six missed sets. The workstation also needs the Kit graphics index checked against
the physical adapter in its GPU table.
