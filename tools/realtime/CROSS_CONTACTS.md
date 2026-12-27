# B601-RS contact fidelity

**Use these commands in simulation only.** They deliberately drive both arms into the same space. Keep the stress probes off physical robots.

## Measured on the RTX 5060

As of 2026-12-18 ET, **34 of 35 comparisons matched plain Isaac Sim byte for byte.** These fresh processes used the pinned Arena image, PhysX `4f2103c3` and CUDA 12.8.1. The check covers field names, dtypes, shapes and payloads, including signed zeros. Across 375,040 recorded physics steps and 382,501,765 array elements, 10 raw components differed. The totals include the separately replayed breakaway prefixes. They exclude the switch controls, stock repeats and earlier development runs.


The tight tube rim grip differed in 2 unfiltered force fields on the left fixed finger. The largest difference was 9.53674316e-07 N. The strict check failed for this replay. Across all the stock checks, 10 of the 10 changed values appeared at the same sensor, sample and axis. Poses, joint states, wrenches, pair forces, controller readings and the task result matched exactly. See [the raw readings](#raw-rim-grip-readings) below.

**2× was not reliable across this suite.** Of 31 inputs, 9 passed all three unpaced runs. Of those, 8 kept delay to one period or less during a separate scheduled run and 5 met every 60 Hz deadline. Each input ran in a fresh headless process with cameras off.

The accelerated path handled all 13,865 loaded arm-contact steps in the gated comparisons. A step counts when the normal force on an opposing body pair exceeds 0.5 N. The table below compares the median of three new runs with one run of each baseline. Rates include the control loop and all eight substeps. The previous accelerator differed from stock during the loaded turn.

| Commands | Stock rate | Previous rate | Current median rate | Current vs stock | Current vs previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct press, seed 0 | 0.119× | 0.515× | 2.444× | 20.51× | 4.74× |
| Loaded opening at 8.6° | 0.111× | 1.046× | 2.063× | 18.66× | 1.97× |

At the separately tested **1.30×** schedule, 16 of 31 workloads met every deadline and 31 stayed within one period. All scheduled runs retained every command.

The contact paths are opt-in. Use `ISAAC_ACCELERATOR_CROSS_ARM=1` for the arm solver and also set `ISAAC_ACCELERATOR_SEAL=1` for the tight-seal scenes. See [Reproduce the comparison](#reproduce-the-comparison) for the cache, build and launch commands.

### What changed in the simulator?

The new code lives in the accelerator and EHSBench checkouts. The installed Isaac Sim libraries are unchanged. Both workloads in the table use eight physics steps per command at 240 Hz, with 192 position iterations and one velocity iteration.

- **Arm contact.** The CUDA solver evaluates a shared contact once and applies its two impulses in the order PhysX uses for each arm. It handles up to 64 moving articulation endpoints, up from 20. The inspector rejects unsupported layouts before the solver writes results.
- **Cap and vessel contact.** The extended solver handles the tight seal’s angular damper and compliant contacts. It preserves the rounding order on re-engagement. Convex–mesh collision detection now handles up to 32 simultaneous contact managers. Larger lists use the installed PhysX kernels.
- **Control and reset.** The control loop groups compatible joint updates and state reads. At an episode boundary it hands the same command back to the managed reset path. It preserves the control rate and does not skip physics steps to meet a deadline.
- **Comparison.** The benchmark records body motion, joint state and contact forces after each physics update. Separate counters identify which solver paths actually ran. Timing trials replay the same command bytes with this recording disabled.

For the implementation, start with `isaac-sim-accelerator/isaac_sim_accelerator/native/launch.cpp`, `solver.cu` and `island.cuh`. The benchmark and replay checks live under `ehsbench/arena/` in both EHSBench checkouts. The feedback checkout supplies the tight-seal scene.

### Replay details

The comparison uses the same actions, task, reset seed, actuator settings, 30 Hz control loop, eight 240 Hz physics steps per command, 192 position iterations and one velocity iteration. It checks motion and force data at physics rate, and the recorded control state and outcomes at each command. The two torque probes instead record the dedicated hold, release and reset sequences.

An exact replay can reproduce a manipulation failure. “End” indicates that the input ended before success or termination. “Probe” is a diagnostic sequence.

| Run | Physics steps | Fields | Arm contact steps | Peak N | Outcome | All bytes equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bimanual direct press and offset pass, seed 0 | 2,888 | 98 | 795 | 120.87 | Probe | Yes |
| Bimanual direct press and offset pass, seed 1 | 2,888 | 98 | 795 | 120.87 | Probe | Yes |
| Bimanual direct press and offset pass, seed 2 | 2,888 | 98 | 795 | 120.87 | Probe | Yes |
| Two simultaneous fingertip pairs | 2,248 | 98 | 462 | 20.99 | Probe | Yes |
| Separate impacts at links 4 and 5 | 3,568 | 98 | 588 | 86.03 | Probe | Yes |
| Bottle opening with contact at 8.6 degrees | 16,896 | 92 | 63 | 26.89 | Success | Yes |
| Right-handed opening, seed 3 | 17,176 | 92 | — | — | Success | Yes |
| Right-handed turn with arm contact at 8 degrees | 17,176 | 92 | 35 | 19.36 | Success | Yes |
| One jaw on neck, cap and opposing finger | 15,832 | 92 | 951 | 36.24 | Success | Yes |
| Direct finger contact during tube opening | 15,704 | 98 | 347 | 7.27 | Success | Yes |
| Rapid reversal during gripper slew | 3,128 | 93 | 677 | 17.54 | Probe | Yes |
| Nested grippers with a role swap | 6,408 | 93 | 757 | 2.34 | Probe | Yes |
| Tight bottle with three loads on one jaw during breakaway | 18,368 | 93 | 3,447 | 27.66 | Success | Yes |
| Tight tube with a direct finger collision | 15,704 | 99 | 1,016 | 22.54 | Success | Yes |
| Tight tube rim, cap and opposite finger under the seal brake | 17,872 | 99 | 1,153 | 21.30 | Success | No |
| Tight tube near miss with a 1 mm higher grip | 16,240 | 99 | 1,041 | 24.51 | End | Yes |
| Tight bottle with contact at 8.6 degrees | 16,896 | 93 | 55 | 17.27 | Success | Yes |
| Tight tube opening | 24,176 | 99 | — | — | Success | Yes |
| Breakaway, centered regrasp and opening | 19,160 | 93 | 72 | 17.10 | Success | Yes |
| Rim catch and regrasp | 19,160 | 93 | 74 | 18.74 | Success | Yes |
| Jammed breakaway prefix | 6,400 | 93 | 74 | 18.74 | Probe | Yes |
| Centered breakaway prefix | 6,400 | 93 | 72 | 17.10 | Probe | Yes |
| Tight bottle, 9 degree grasp prefix | 7,480 | 93 | 225 | 65.35 | Probe | Yes |
| Tight bottle torque and reset | 328 | 25 | — | — | Probe | Yes |
| Tight tube torque and reset | 328 | 27 | — | — | Probe | Yes |
| Failed 9 degree opening | 16,896 | 92 | 272 | 47.86 | Failure | Yes |
| Bottle slip and recovery at 5.5 degrees | 16,896 | 92 | 99 | 47.09 | Success | Yes |
| Scripted tube lift | 2,920 | 54 | — | — | Success | Yes |
| Original bottle opening | 16,896 | 48 | — | — | Success | Yes |
| Tube lift, corrected seed 21 approach | 2,976 | 54 | — | — | Success | Yes |
| Wrist self-contact and release | 2,800 | 54 | — | — | Probe | Yes |
| Bottle lift | 3,520 | 48 | — | — | Success | Yes |
| Tube pick and place | 5,768 | 60 | — | — | Success | Yes |
| Bottle pick and place | 6,872 | 60 | — | — | Success | Yes |
| Tube opening | 24,184 | 54 | — | — | Success | Yes |

Dashes mark runs without a cross-contact gate. A load requires more than 0.5 N. All loaded samples in the gated comparisons used the accelerated cross-arm path.

- Both fingertip pairs carried load together on 427 of 462 loaded samples. The forearm sweep produced 258 isolated link 4 contacts and 330 isolated link 5 contacts, counted by physics step.
- The compliant pads carried two simultaneous fingertip loads with the left hand outside on 362 samples and the right hand outside on 360. The rapid reversal still registered 634 dual contacts, with the right hand at least 8 mm wider on 0 of them.
- On seed 3, the left hand held the vessel and the right hand turned the cap. The original opening had no inter-arm load. With an 8° left-hand tilt the right palm contacted the left forearm for 35 steps, with 4.00° of net progress under four-jaw load. Both openings succeeded.
- Standard seal at 8.6° had 57 forward samples during simultaneous arm, vessel and cap loads. Signed progress across all loaded samples was +7.04°. Backward slip is included.
- Tight seal at 8.6° had 54 forward samples during simultaneous arm, vessel and cap loads. Signed progress across all loaded samples was +6.64°. Backward slip is included.
- Recoverable slip at 5.5° had 49 forward samples during simultaneous arm, vessel and cap loads. Signed progress across all loaded samples was -5.79°. Backward slip is included.
- Failed opening at 9° had 132 forward samples during simultaneous arm, vessel and cap loads. Signed progress across all loaded samples was -8.52°. Backward slip is included.
- On the 935-command tight grasp, the cap advanced on 47 of 126 steps with both grippers holding and both arms in contact. Net movement over those 126 steps was -13.88°. Backward slip outweighed forward motion.

### A finger contacts both objects and the opposite hand

All six trials start with a seated cap. For each recorded physics step we first require both jaws of one hand on the cap and both jaws of the other on the vessel. Either hand can turn. For each successive column we apply another condition to that same step.

- **Fingers** requires two opposing fingers to touch directly.
- **Both objects** also requires one of those two fingers to press on both the cap and the vessel.
- **Seal enabled** also requires a positive seal torque limit at the start of the step. A dash means there was no seal drive in this task.

Each cell shows forward steps / qualifying steps and the sum of the signed angle changes over all qualifying steps. “Forward” requires more than 0.05 rad/s. The sum includes backward slip and excludes motion between contact intervals. The outcome covers the whole command sequence.

| Trial | Fingers | Both objects | Seal enabled | Outcome |
| --- | ---: | ---: | ---: | ---: |
| Tube | 40 / 40 (+5.93°) | 0 / 0 | — | Success |
| Tight tube | 411 / 890 (+45.78°) | 1 / 11 (+0.02°) | 0 / 0 | Success |
| Tight tube, higher grasp | 354 / 824 (+37.03°) | 1 / 3 (+0.07°) | 0 / 0 | End |
| Tight tube, rim grasp | 289 / 335 (+26.00°) | 32 / 50 (+1.55°) | 17 / 17 (+1.06°) | Success |
| Bottle neck | 175 / 598 (+12.87°) | 139 / 561 (+8.03°) | — | Success |
| Tight bottle neck | 946 / 2,054 (+73.39°) | 815 / 1,566 (+60.58°) | 25 / 40 (+2.20°) | Success |

The contact checks require at least four forward steps and at least 0.01 rad of signed progress. The tube, tight tube and higher grasp must pass the fingers check. The ordinary bottle must also pass the both-objects check. The tight bottle and rim grasp must pass all three. For those two runs, each credited step must use both accelerated paths.

#### Longest uninterrupted forward turns

The next table follows the same two opposing fingers and the same cap holder throughout each interval. Under “Both objects” and “Seal enabled”, the same finger must keep all three loads. Any loss of grip, reverse or slow step, or motion outside the seating limits breaks the interval. In the final column, a zero seal limit also breaks it. Ties use the earliest interval.

Each cell gives the number of consecutive physics steps and the angle advanced during those steps. Zero means that no interval qualified. A dash means the trial had no seal drive. These intervals describe the contact history. The checks above still count all qualifying samples, including any backward motion in the signed totals.

| Trial | Fingers | Both objects | Seal enabled |
| --- | ---: | ---: | ---: |
| Tube | 7 (1.07°) | 0 | — |
| Tight tube | 203 (29.73°) | 1 (0.03°) | 0 |
| Tight tube, higher grasp | 83 (11.83°) | 1 (0.07°) | 0 |
| Tight tube, rim grasp | 99 (9.54°) | 10 (0.57°) | 10 (0.57°) |
| Bottle neck | 7 (0.80°) | 6 (0.92°) | — |
| Tight bottle neck | 123 (14.78°) | 123 (14.78°) | 20 (1.65°) |

On the tight tube, the left fixed and right moving fingers stayed in contact from sample 3,975 through 4,177 inclusive. The right hand held the cap. Over 0.846 simulated seconds the cap gained 29.73°. The smallest required normal force across those samples was 0.579 N.

#### Command times during direct finger contact

Each row uses the most restrictive tested load for that input, shown in the second column. One or more qualifying steps put a command in the row. The mean covers all eight physics steps of those commands, pooled across three fresh unpaced runs. All three counts the commands that took over 16.67 ms on every run. Also paced counts the subset that again took over 16.67 ms in scheduled playback, excluding delays carried forward from earlier commands.

| Trial | Load tested | Steps | Commands | Mean (ms) | All three | Also paced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tube | Fingers | 40 | 10 | 19.52 | 10 | 10 |
| Tight tube | Both objects | 11 | 3 | 21.78 | 3 | 3 |
| Tight tube, higher grasp | Both objects | 3 | 1 | 22.37 | 1 | 1 |
| Tight tube, rim grasp | Seal enabled | 17 | 4 | 23.05 | 4 | 4 |
| Bottle neck | Both objects | 561 | 93 | 19.12 | 93 | 93 |
| Tight bottle neck | Seal enabled | 40 | 8 | 21.90 | 8 | 8 |

The bottle trials and the rim grip require more than direct finger contact. Each measurement includes work outside the contact solver.

### Repeated resets in one scene

Each sequence ran in two fresh stock processes and once with acceleration. The stock processes produced identical traces when given the same sequence. Each process reset the scene before every episode, including after the jammed opening. The comparison paired episodes at the same positions in the sequence. All 15 episodes matched across 130,936 additional physics steps and 146,599,586 recorded values. The settling periods matched across 1,800 more steps and 1,997,670 recorded values. These separate trials are excluded from the totals above.

Episode 2 of the opening sequence succeeded after 2,146 of 2,147 requested commands. All three processes stopped at the same successful termination. Unused commands are excluded from the step and value counts.

Episode 1 of the neck sequence succeeded after 2,296 of 2,360 requested commands. All three processes stopped at the same successful termination. Unused commands are excluded from the step and value counts.

Episode 2 of the neck sequence succeeded after 2,299 of 2,360 requested commands. All three processes stopped at the same successful termination. Unused commands are excluded from the step and value counts.

| Sequence of inputs | Physics steps | Steps with arm contact | Changed over shared input | Length only | Initial cap shift, mm | Peak cap shift, mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| press → fingers → forearm → press2 → press | 14,480 | 3,437 | 36/98 | 0 | 0.996800 | 1.000988 |
| jam → rapid → nested → center → jam | 28,736 | 1,663 | 54/93 | 0 | 0.258515 | 0.961850 |
| turn → turn3 → turn | 50,960 | 170 | 52/92 | 0 | 0.597814 | 0.606899 |
| sealneckfull → sealneckfull | 36,760 | 7,331 | 57/93 | 34 | 0.486204 | 8.562619 |

The last four columns compare the first and last episodes within plain Isaac Sim. Both received the same input file, task and seed. The shared input ends with the earlier terminal event. Fields differing only in length appear in the next column. The cap shift is the 3D distance between the two cap centers at the first 240 Hz sample and its maximum over the shared part of the two replays. A fresh process can start with a different contact history than a reset scene.

### Running each input alone or after another episode

In plain Isaac Sim, 4 of 4 first episodes exactly reproduced their standalone recordings. Of the later episodes, 11 of 11 differed from their standalone runs during shared commands, including 7 with different arm contact counts. The two stock processes still agreed when they ran the same sequence in the same order.

Both columns in each arrow use stock Isaac Sim. The first number is from a fresh scene and the second is from the sequence. Peak cap shifts and contact counts use only the shared commands. The reported command counts include the actual ending of each run. Arm contact uses a 0.5 N threshold. A dash means there was no seal drive.

| Sequence and episode | Input | Commands | Arm contact steps | Jaw on both objects under seal resistance | Peak cap shift, mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| hands 1 | press | 361 → 361 | 795 → 795 | — | 0.00000 |
| hands 2 | fingers | 281 → 281 | 462 → 464 | — | 0.03032 |
| hands 3 | forearm | 446 → 446 | 588 → 588 | — | 0.07464 |
| hands 4 | press2 | 361 → 361 | 795 → 795 | — | 4.03147 |
| hands 5 | press | 361 → 361 | 795 → 795 | — | 1.00099 |
| brake 1 | jam | 800 → 800 | 74 → 74 | 74 → 74 | 0.00000 |
| brake 2 | rapid | 391 → 391 | 677 → 676 | 0 → 0 | 0.49334 |
| brake 3 | nested | 801 → 801 | 757 → 756 | 0 → 0 | 0.49314 |
| brake 4 | center | 800 → 800 | 72 → 84 | 54 → 70 | 0.73009 |
| brake 5 | jam | 800 → 800 | 74 → 73 | 74 → 73 | 0.96185 |
| opening 1 | turn | 2,112 → 2,112 | 63 → 63 | — | 0.00000 |
| opening 2 | turn3 | 2,147 → 2,146 | 35 → 35 | — | 0.59942 |
| opening 3 | turn | 2,112 → 2,112 | 63 → 72 | — | 0.60690 |
| neck 1 | sealneckfull | 2,296 → 2,296 | 3,447 → 3,447 | 40 → 40 | 0.00000 |
| neck 2 | sealneckfull | 2,296 → 2,299 | 3,447 → 3,884 | 40 → 35 | 8.56262 |

### Pose differences before the first command

This comparison begins with the first physics fetch during reset. Each episode has 120 settling steps, or half a simulated second. The rows compare two resets in one stock process. The last column gives the shortest rotation between the two settled cap orientations.

| Sequence | First changed fetch | Bottle at first fetch, mm | Bottle after settling, mm | Cap at first fetch, mm | Cap after settling, mm | Cap after settling, degrees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hands | 1 | 0.317132 | 0.649524 | 0.026660 | 0.982223 | 0.335342 |
| brake | 1 | 0.164695 | 0.384728 | 0.040299 | 0.258510 | 0.352236 |
| opening | 1 | 0.214541 | 0.569723 | 0.054642 | 0.597814 | 1.204759 |
| neck | 1 | 0.258126 | 0.694308 | 0.068688 | 0.486204 | 0.126578 |

- Repeating 2 tight bottle tests in stock Isaac Sim with additional sensors reproduced all 22,842,110 values from the earlier recordings. The extra channels cover arm contact and the seal limit. These stock repeat checks are counted separately.
- The centered approach gave 72 simultaneous four-jaw, seal and cross-arm load samples. On 54 of those steps one jaw contacted both objects. The cap gained 1.43° during that overlap, with a peak of 8.73 N against the vessel. The regrasp completed the opening.
- The rim catch gave 74 simultaneous four-jaw, seal and cross-arm load samples. On 74 of those steps one jaw contacted both objects. The cap gained 1.45° during that overlap, with a peak of 34.79 N against the vessel. The regrasp completed the opening.
- On 177,392 tight-model steps the audit compared the batched vessel and cap pose bytes with the two original Isaac reads before applying the brake. The accelerated path reuses one CPU buffer and waits for the copy on every step. These extra reads were disabled for the timing trials.
- During recovery, 2,983 convex–mesh queries needed more than 16 contact managers. The expanded traversal handled 2,983 of them. These counters track collision detection separately from the position solver.
- For the rim catch and regrasp, 235 steps required more than 32 articulation endpoints. On 92 of those steps the accelerated solver handled both the seal drive and an arm pair. The recorded arm-to-arm force exceeded 0.5 N on 74 of those joint steps.
- For the tight bottle-neck opening, 1,190 steps required more than 32 articulation endpoints. On 38 of those steps the accelerated solver handled both the seal drive and an arm pair. The recorded arm-to-arm force exceeded 0.5 N on 26 of those joint steps.
- For the tight tube rim test, 0 steps required more than 32 articulation endpoints. On 0 of those steps the accelerated solver handled both the seal drive and an arm pair. The recorded arm-to-arm force exceeded 0.5 N on 0 of those joint steps.

### What reached the controller?

The two backends each recorded 63,165 commands across 48 primary and ordered histories. At each command boundary, 5,024,443 motion components in total matched the eighth physics fetch exactly. They include position and speed for all nine joints on each arm, including the gripper mimic joints, plus body positions, quaternions and velocities. Another 1,190 components matched the last settling fetch at the start of the ordered episodes.

At the 25 episode endings, the diagnostic angular velocities in the control snapshot came from Isaac Lab after automatic reset. All 258 components were positive zero in each backend. They are counted separately. Use the last three components of each final `physics.*.velocity` sample for the physical angular velocity immediately before reset. Both backends recorded the same values.

Across 40 instrumented histories, the offline check reconstructed all 439,384 public finger readings, including 136,379 nonzero values. Every value matched exactly. Each reading uses the length of the vector sum of normal force and friction on a finger from one object at the eighth physics fetch.

The comparison of 1,757,536 pairs of unfiltered force vectors on the two left fingers found 4 differing components. These came from two sensors on the same fixed finger in the stock rim-grip recording.

The contact tests above use normal force above 0.5 N. Including friction moved 219 public readings above that threshold and 4 back to or below it. This comparison leaves the collision tests unchanged.

### Which contacts occurred between reads?

The 23 stress tests produced the same counts on both builds. The calculation keeps the 240 Hz physics unchanged and reads the force history every eighth, fourth or second step. It treats consecutive loaded steps as one interval. A gap ends the interval, even when the same body pair comes back into contact later in that command. All frequencies are in simulation time.

| Condition | Intervals | One step | Missed at 30 Hz | Missed at 60 Hz | Missed at 120 Hz |
| --- | ---: | ---: | ---: | ---: | ---: |
| Any inter-arm force | 182 | 57 | 81 | 60 | 39 |
| Individual opposing pairs | 268 | 81 | 123 | 87 | 49 |
| Individual jaw and object pairs | 1,698 | 548 | 799 | 551 | 248 |
| Finger on both objects and opposing finger | 118 | 32 | 55 | 35 | 15 |
| Same, during a seated grip | 143 | 59 | 82 | 58 | 20 |
| Same grip, seal engaged | 8 | 3 | 3 | 3 | 2 |

The jaw and object pairs use the length of the normal plus friction vector, as in the controller. The other rows use normal load. The threshold is strictly above 0.5 N. The last two rows require the same seated, four-jaw grip as the contact audit. Counts include repeated command prefixes.

At 240 Hz, one finger touched both objects and the opposite hand on 3,601 steps. Of these, 2,191 also had a seated four-jaw grip and 57 had both the grip and a positive seal torque limit. Applying more conditions can split one long contact into several short intervals.

At the command level, 65 of 1,804 commands with an inter-arm load had no such load at the last step. For example, command 733 in `sealneck-stock` reached 27.66 N at sample 5,861 and ended at 0.00 N at sample 5,863. The report lets you inspect all eight samples.

For the individual jaw and object pairs, the largest peak with a below-threshold final reading occurred in `recover-stock` on left moving / cap. The force reached 35.09 N within command 1,243 and was 0.00 N at the controller read. The end reading was correct on both builds.

### Contact impulse during a command

Integrating the measured pair forces over all eight steps yielded the same normal and friction impulses on both builds for all 87,573 nonzero pair and command combinations. The count includes contacts below 0.5 N and impulses that cancel within a command. Repeated inputs remain separate. The archive includes one row per combination in `contact-impulses.csv`.

The table gives the root mean square length of the impulse error in N·s if the last force of each sampling interval is held across that interval. It uses the full normal plus friction vector for every pair. The reference uses all eight steps. Each command and pair with any nonzero force has equal weight.

| Pair | Combinations | 30 Hz | 60 Hz | 120 Hz |
| --- | ---: | ---: | ---: | ---: |
| Opposing arm links | 2,260 | 0.1530 | 0.0742 | 0.0356 |
| Jaw and object | 85,313 | 0.0368 | 0.0228 | 0.0139 |

In `sealneck-stock`, command 733 reached 27.66 N of normal force on `gripper_left / gripper_right`. The final reading was 0.00 N. The integrated normal plus friction vector was (0.4518, 0.3581, -0.4373) N·s, with magnitude 0.7236 N·s.

In `recover-stock`, command 1,243 reached 35.09 N of resultant force on `left moving / cap`. The final reading was 0.00 N. The integrated normal plus friction vector was (-0.0633, 0.0817, -0.0895) N·s, with magnitude 0.1368 N·s.

These are estimates from the recorded pair matrices. They exclude other bodies and joint loads. They preserve the measured force history for analysis and leave the controller and its 30 Hz inputs unchanged.

### Raw rim-grip readings

The strict test compares the first stock run with the current build. The table also shows differences from a fresh stock run, the first 560 commands on stock Isaac with additional reads, and an earlier accelerated build. A component is one axis of one vector at one physics sample. The spacing column measures the largest change in adjacent float32 values (ULPs).

| Compared with first stock run | Changed components | Largest difference in N | Largest spacing in ULPs |
| --- | ---: | ---: | ---: |
| Stock repeat | 5 | 9.53674316e-07 | 1 |
| Stock prefix | 7 | 9.53674316e-07 | 1 |
| Stock prefix, all fields refreshed | 6 | 9.53674316e-07 | 1 |
| Stock, repeated measurements throughout | 4 | 9.53674316e-07 | 1 |
| Earlier accelerated build | 13 | 9.53674316e-07 | 1 |
| Current build | 10 | 9.53674316e-07 | 1 |
| Current build, first 560 commands | 10 | 9.53674316e-07 | 1 |
| Current build, repeated measurements throughout | 10 | 9.53674316e-07 | 1 |

On plain Isaac, the diagnostic sampled the same force views 256 times each at steps 4,224 to 4,479 (zero based). The simulator step count stayed fixed during each set of reads. 0 aggregate force components varied across those reads. A separate stock run refreshed every field in the normal recording order on each read. In that run 0 aggregate components varied during the fixed-step reads. Between these two fresh stock runs, 0 of 3,072 components produced different sets of observed values. Every filtered pair force was identical to the original stock recording.

- Earlier accelerated build — of 13 changed components, plain Isaac produced 2 identical bit patterns on the same sensor at the same sample during repeated reads. Including the stock runs in this table gives 9 on the same sensor and 9 across both views of the same finger. 4 were absent from those stock observations.
- Current build — of 10 changed components, plain Isaac produced 2 identical bit patterns on the same sensor at the same sample during repeated reads. Including the stock runs in this table gives 9 on the same sensor and 9 across both views of the same finger. 1 were absent from those stock observations.
- Current build, first 560 commands — of 10 changed components, plain Isaac produced 2 identical bit patterns on the same sensor at the same sample during repeated reads. Including the stock runs in this table gives 8 on the same sensor and 8 across both views of the same finger. 2 were absent from those stock observations.
- Current build, repeated measurements throughout — of 10 changed components, plain Isaac produced 2 identical bit patterns on the same sensor at the same sample during repeated reads. Including the stock runs in this table gives 7 on the same sensor and 7 across both views of the same finger. 3 were absent from those stock observations.

The accelerated build repeated the same measurements during another run of the prefix. Of the 3,072 combinations of sensor field, physics step and axis, 0 varied within at least one backend. The sets of observed float32 values differed at 6 combinations. Counting each combination separately, the accelerator returned 6 words absent from the paired stock reads, and stock returned 6 absent from the paired accelerated reads. These counts describe only the two observed runs.

Two more full recordings, one per backend, preserved the ordinary readings and requested the same eight fields twice more at each step. The clock stayed fixed across the three reads. Each pass compares 1,394,016 raw components, including 214,464 unfiltered values. These extra measurements are separate from the primary byte comparison.

| Within the two additional runs | Changed components | Largest difference in N |
| --- | ---: | ---: |
| Stock and accelerated, first read | 10 | 9.53674316e-07 |
| Stock and accelerated, second read | 6 | 9.53674316e-07 |
| Stock and accelerated, third read | 6 | 9.53674316e-07 |
| Stock, first to second read | 4 | 9.53674316e-07 |
| Stock, second to third read | 0 | 0 |
| Accelerated, first to second read | 10 | 9.53674316e-07 |
| Accelerated, second to third read | 0 | 0 |

- Earlier accelerated build — 10 physics samples from 4,366 to 4,391 contained changed readings. On 10 of them both opposing finger pairs carried load while both left fingers held the vessel and both right fingers held the cap. The brake was on for 0 of the affected samples.
- Current build — 7 physics samples from 4,366 to 4,391 contained changed readings. On 7 of them both opposing finger pairs carried load while both left fingers held the vessel and both right fingers held the cap. The brake was on for 0 of the affected samples.

- Plain repeat — for 5 of 5 changed components, only the right moving finger and the vessel supplied nonzero filtered vectors. Their float32 sum matched the first stock reading 1 times, the comparison reading 4 times and neither 0 times.
- Earlier accelerator — for 13 of 13 changed components, only the right moving finger and the vessel supplied nonzero filtered vectors. Their float32 sum matched the first stock reading 7 times, the comparison reading 6 times and neither 0 times.
- Selected build — for 10 of 10 changed components, only the right moving finger and the vessel supplied nonzero filtered vectors. Their float32 sum matched the first stock reading 4 times, the comparison reading 6 times and neither 0 times.

The two filtered vectors are already rounded. Adding them is a diagnostic. It does not recover the order of operations inside the sensor or count as another stock observation.

The offline report lists the sample, axis, raw words and magnitude of each difference. A repeated value on stock Isaac shows what that sensor can return in this setup. It cannot establish the cause of a particular difference. No error tolerance is applied.

#### Individual points on the fixed finger

Two additional processes, one per backend, replayed the first 560 commands. After each ordinary reading from samples 4,224 through 4,479, another view on the left fixed finger recorded normal contacts and friction anchors for 11 opposing bodies. Each row includes the point position. Normal contacts also include direction and separation. The simulation clock stayed fixed during each set of readings.

Each group contains the rows for one opposing body at one step. The unfiltered normal data group all bodies together at each step and exclude the actor identifiers. The changed column counts groups with a different number of rows or any different values, including signed zeros. Rows that only changed order count separately.

| Measurement | Stock rows | Accelerated rows | Groups | Changed | Order only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Normal impulses | 2,478 | 2,478 | 2,816 | 0 | 2 |
| Friction impulses | 1,557 | 1,557 | 2,816 | 0 | 0 |
| Normal forces | 2,478 | 2,478 | 2,816 | 0 | 2 |
| Friction forces | 1,557 | 1,557 | 2,816 | 0 | 0 |
| Unfiltered normal impulses | 2,478 | 2,478 | 256 | 0 | 17 |

The additional view reported 0 differences in 33,792 filtered impulse and force components across the two processes. In this additional stock run alone, 4 of the 10 changed net-force values appeared on the original sensor at the same step and axis. Counting either of the original sensors gave 4 and including the additional view gave 4. These counts are separate from the repeated stock reads above.

For each difference from the primary run, the following check tries every sequential addition order for up to 11 nonzero measured components from this extra stock run. It uses float32 operations at each step. The test converts scalar normal impulses to vectors before summation. Friction impulses are already vectors. The last column counts locations where both readings can arise from the very same terms. An arithmetic possibility does not establish the actual reduction order or count as a measured occurrence.

| Calculation | Checked | Can produce stock | Can produce accelerated | Can produce both |
| --- | ---: | ---: | ---: | ---: |
| Sum impulses, divide by time step | 10 | 7 | 8 | 5 |
| Sum impulses, multiply by 240 | 10 | 5 | 6 | 1 |
| Sum forces | 10 | 9 | 10 | 9 |

Counting the ordinary stock readings from the point probe together with the earlier stock observations, 10 of the 10 values that differed in the primary comparison appeared on the same sensor at the same sample and axis. This count excludes the new view, accelerated readings and calculations.

#### Did the readings occur together?

At 7 of the 7 affected physics steps, one or more of 5 additional stock recordings matched all 71 physics fields together. Over a complete command, a single stock recording matched all eight steps on 3 of the 4 affected commands. The comparison includes the originally unchanged steps. It uses the ordinary first reading and excludes rereads and calculated sums.

| Command | Changed components | Changed physics samples | Stock recordings matching the full command |
| --- | ---: | ---: | ---: |
| 546 | 1 | 4,366 | `sealrim-plain2`, `rimSequence` |
| 547 | 1 | 4,368 | `sealrim-plain2`, `rimViewProbe`, `rimSequence` |
| 548 | 1 | 4,382 | `rimViewProbe`, `rimSequence` |
| 549 | 7 | 4,384, 4,385, 4,386, 4,391 | None |

Physics samples start at zero and commands at one. Over all 256 diagnostic steps, 0 additional stock recordings matched the accelerated readings throughout. These comparisons leave the original byte failure in place.

#### What force was present at a positive reported separation?

The left fixed finger carried more than 0.5 N of normal force from both the right moving finger and the tube on 164 of 256 steps. Each pair uses the magnitude of its recorded normal force. The last column requires every normal point for that pair to report a positive separation on the same loaded step, including points with zero impulse.

| Other body | Normal points | Nonzero normal impulse | Separation on nonzero points, mm | Loaded steps | Loaded with only positive separations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Right moving finger | 810 | 403 | -0.0850 to +0.3136 | 214 | 117 |
| Tube | 1,668 | 403 | -0.5470 to +0.0436 | 206 | 0 |

At sample 4,378, the two fingers reported a normal force of 9.095 N even though their reported separations ranged from 0.0277 to 0.3026 mm. The same result occurred in stock and accelerated probes. The force threshold counts load. The reported separations do not establish whether the visible meshes intersected.

The next table gives the largest absolute moment from each opposing body on the measured jaw, retaining the sign. The lever arms run from the post-step vessel origin to each normal point or friction anchor. The calculation projects the moment of each impulse onto the vessel axis and divides by the step duration. These equivalent moments describe the measured jaw. They do not give the torque on the cap or the brake.

| Other body | Physics sample | Normal, N·m | Friction, N·m | Total, N·m |
| --- | ---: | ---: | ---: | ---: |
| Right moving finger | 4,453 | +0.137504 | +0.258915 | +0.396419 |
| Tube | 4,386 | -0.015710 | +0.088670 | +0.072960 |

The stock and accelerated point calculations agreed. Comparing the sums of individual impulses in float64 against the recorded pair vectors gave maximum component differences of 6.91e-09 N·s for normal impulses and 3.73e-09 N·s for friction.

#### What grouping the contacts changes

A second calculation groups points on the same body when their normal directions match bit for bit. It adds the scalar impulses before multiplying by the normal, assigns friction anchors to the nearest point and converts each group to force with the float32 reciprocal of the step duration. The test tries all sequential group orders. Each vector must use one order for X, Y and Z. It never changes a recorded value.

| Point source | Groups | Most per step | Ambiguous anchors | Pair components missed in first order | Net vectors missed in any order | Both primary readings possible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 839 | 5 | 0 | 0 of 33,792 | 0 of 1,024 | 10 of 10 |
| Accelerated | 839 | 5 | 0 | 0 of 33,792 | 0 of 1,024 | 10 of 10 |

With the stock impulses as input, 0 of 800,768 additional three-axis force readings fell outside the possible sums. These include repeated observations at the same physics step. A single common order for all four separate force and impulse readings failed at 2 of the 256 stock steps. The traces do not identify internal contact groups or accumulation order, so the model establishes numerical consistency only.

At sample 4,385, the four stock contributions to the Z component of the normal force were A `be5989c6`, B `3ca715b6`, C `3c3f0e1c`, D `80000000` in float32 hexadecimal. Adding from left to right, A + B + C + D yields `be38b62d` and B + C + A + D yields `be38b62e`. The report recomputes these sums for each changed component.


### Which opening threshold did the cap reach?

The benchmark checks for at least 15 mm of rise or 20 mm of sideways motion relative to the vessel. The offline calculation projects the observed separation onto the vessel’s moving axis at every physics step. It checks the decision at every eighth step against the recorded outcome. Public poses at all 56,438 control samples matched the last physics fetch bit for bit.

Across 32 opening histories, including partial and repeated runs, 20 reached the height criterion and 0 finished by lateral displacement alone. The final twist is the unwrapped cap rotation around the vessel axis. It includes any free rotation after thread contact is lost.

| Test | Final twist (°) | Final rise (mm) | Max radial offset (mm) | Criterion at termination |
| --- | ---: | ---: | ---: | ---: |
| Tube | 471.27 | 15.432 | 0.905 | Rise |
| Tight tube | 465.49 | 15.492 | 1.086 | Rise |
| Higher grip | 430.54 | 6.170 | 1.868 | Neither |
| Tight rim | 499.63 | 15.204 | 1.121 | Rise |
| Neck | 472.25 | 15.087 | 2.006 | Rise |
| Tight neck | 492.98 | 15.011 | 1.137 | Rise |
| Regrasp | 526.53 | 15.086 | 2.570 | Rise |
| Slip at 9° | 313.36 | 3.783 | 0.642 | Neither |

### Did the skirt clear the threads and the lip?

All 15 successful fresh openings and 5 successful openings after resets placed the cap completely above the threaded section of the neck. At the last sample, the lowest point of the cap was 5.56–7.49 mm above the top of that section. Even the highest point of the bottom rim was still 0.28–1.85 mm below the vessel lip. **The recordings establish thread separation. They end before the whole cap rises above the mouth.** The benchmark’s original success checks are unchanged.

The cap and neck collision meshes matched between the ordinary and tight scenes. All four vertex and triangle lists matched the procedural mesh generator. The check projects their geometry onto the moving vessel axis at each of 451,504 physics samples. All recorded cap and vessel poses and outcomes were byte-identical between stock and accelerated runs. The positive gap is a sufficient condition for separation along this axis. Overlap alone does not demonstrate contact. This geometric check uses the input triangles and makes no assumption about forces in the cooked signed distance fields.

At the first full revolution, the cap had risen 3.72–4.11 mm across the successful fresh openings. The nominal pitch is 4.23 mm per turn. The coaxial withdrawal estimate of 1.29 turns corresponds to 5.4567 mm of rise. In 4 of these openings, the cap rose past this height and dropped below it again.

| Attempt | Rise at first turn (mm) | Peak tilt (°) | First sample above threads | Twist there (°) | Final thread gap (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Loaded turn | 3.903 | 1.021 | 16,821 | 513.83 | 7.255 |
| Tight neck | 3.743 | 4.225 | 18,295 | 492.96 | 6.596 |
| Tight rim | 4.036 | 4.014 | 17,792 | 499.62 | 6.075 |
| Higher grip | 4.001 | 7.102 | — | — | -4.043 |
| Regrasp | 4.055 | 4.918 | 19,107 | 526.56 | 5.557 |
| 9° slip | — | 1.963 | — | — | -4.560 |

In the tight rim run, the first crossing of the reference height occurred at 416.19°. The cap dropped below that height 7 times. Its lowest later position was 4.152 mm above the seated height at 404.17°. It recovered and opened. The higher grip reached 6.237 mm and tilted by up to 7.10°. It never cleared the thread’s full height. Samples are numbered from zero. A negative gap means these height ranges overlap. It cannot establish penetration depth.

### Seal transitions

The offline check independently reconstructed 243,708 commanded torque limits from the preceding physics poses in 20 histories. It found 20 releases and 4 re-engagements. The largest absolute difference was 6.7e-16 N·m. The first setting in each trace seeds the reconstruction. In reset trials this includes the transition from settling into the first command.

The calculation uses the vessel frame, unwrapped twist and displacement from the seated center. Each active-to-inactive transition and the reverse must occur on the same 240 Hz step. Numerical differences up to 10⁻¹¹ N·m are allowed only for this separate calculation. Recorded stock and replay arrays still have to agree bit for bit.

| Test | Step | Event | Twist (°) | Offset (mm) | New limit (N·m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regrasp | 6,234 | Release | 8.010 | 0.561 | 0.000000 |
| Regrasp | 6,975 | Engage | 7.922 | 0.168 | 0.001299 |
| Regrasp | 8,486 | Release | 8.003 | 0.173 | 0.000000 |
| Partial grasp | 6,204 | Release | 8.035 | 0.221 | 0.000000 |
| Partial grasp | 6,977 | Engage | 7.825 | 0.153 | 0.002923 |
| Partial grasp | 6,989 | Release | 8.746 | 0.176 | 0.000000 |
| Partial grasp | 6,992 | Engage | 7.894 | 0.132 | 0.001773 |
| Partial grasp | 7,021 | Release | 8.038 | 0.150 | 0.000000 |
| Partial grasp | 7,029 | Engage | 7.932 | 0.171 | 0.001136 |
| Partial grasp | 7,031 | Release | 8.052 | 0.150 | 0.000000 |
| Bottle neck | 4,325 | Release | 8.038 | 0.211 | 0.000000 |
| Tube rim | 4,001 | Release | 8.062 | 0.216 | 0.000000 |

### Torque thresholds and reset

Each trial applied equal and opposite torques to the cap and vessel for one physics step. The table uses the measured twist of the cap relative to the vessel after that step, minus the requested starting angle. The last row returns to the seated configuration. All pose arrays and response measurements agreed on both backends.

| Starting angle (°) | Limit (N·m) | Applied (N·m) | Bottle motion (°) | Tube motion (°) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.35 | 0.30 | -0.0000 | -0.0021 |
| 0 | 0.35 | 0.37 | 0.5795 | 0.3402 |
| 2 | 0.25 | 0.22 | -0.0007 | -0.0017 |
| 2 | 0.25 | 0.28 | 1.6537 | 0.9842 |
| 4 | 0.10 | 0.07 | -0.0010 | -0.0010 |
| 4 | 0.10 | 0.14 | 5.7397 | 3.4692 |
| 8 | 0.00 | 0.02 | 10.0106 | 6.0238 |
| 0 | 0.35 | 0.20 | -0.0000 | -0.0019 |

- Bottle used 320 fused steps, 7 CUDA graph steps and 1 stock step in the 328-step probe. After reset and ten more commands, the relative cap twist was 0.00000°.
- Tube used 320 fused steps, 7 CUDA graph steps and 1 stock step in the 328-step probe. After reset and ten more commands, the relative cap twist was -0.00021°.

The seal limit is a configured torque ceiling. It does not measure applied torque. The 8.6° turn occurs after the seal releases. The two breakaway tests deliberately bring the hand into contact earlier.

A seal re-engagement in the partial grasp exposed a one-increment float difference at physics step 6,977. Rounding the Y product before combining the X and Z multiply-adds, then rounding the damping product before adding the previous impulse, matched 2,268 sampled stock updates. The first divergent impulse is now a native regression test.

A separate GPU test compares the twist drive with the full SDK solver after each of 65,536 synthetic updates. It checks both bodies’ velocities and the accumulated impulse, including changes of direction and both impulse limits.

An early single-contact optimization changed the gripper response on forearm step 910. Inlining let the compiler combine the deferred velocity calculation and its addition to the joint velocity. Rounding the two operations separately restored the SDK result. The loaded-gripper regression test reproduces this case without a full scene.

For nine to sixteen cached endpoints in the extended solver, two lanes check alternating contact rows. The lane that owns the contact still applies its impulses in the original order. The native comparisons cover 73,728 activity checks across both widths and 36,864 cached contact solves.

The mesh solver groups contacts in the same batch and lane order as PhysX. When at least three quarters of the triangles belong to the first manifold, two warps load adjacent groups of 32 triangles and four evaluate consecutive reductions for that manifold. Other distributions use one loader and three solvers per manifold. Every group keeps its original final reduction, including a partial one. The solvers discard later results as soon as an earlier group changes the retained contacts. On the two-loader path a solver can reuse the first cluster center if that same point stays in its lane and still wins outright. Ties go through the full lane-order selection. For the final two contacts the solver computes the next distinct depth while resolving ties at the first. A second lane tied for first beats every other depth. An independent SDK comparison checks the selected contacts on dense, sparse and tied inputs. The timing runs keep the original number of steps and solver iterations.

### Switch and control checks

- Cross-arm switch disabled (off) matched all 2,888 stock physics steps. Of 803 cross-arm candidates, 0 used the cross-arm path. Of 0 drive candidates, 0 used the drive path.
- Loaded breakaway with arm solver disabled (noCross) matched all 6,400 stock physics steps. Of 92 cross-arm candidates, 0 used the cross-arm path. Of 6,234 drive candidates, 6,142 used the drive path.
- Loaded breakaway with seal solver disabled (noSeal) matched all 6,400 stock physics steps. Of 92 cross-arm candidates, 0 used the cross-arm path. Of 6,234 drive candidates, 0 used the drive path.
- The separate lift control check matched 532 snapshots, including 160 after reset. Individual and grouped reads gave the same 26 stage poses per sample, public state, joint velocities, accelerations and targets, processed-step counters, task events and scores.

## Headless timing

These are unpaced runs after reset. Each command includes the normal state read and eight physics steps. The command replays exclude the live policy, cameras and trace readback. “Late” counts commands over the 33.33 ms real-time budget. The last column is the largest queued delay when commands arrive every 16.67 ms.

**9 of 31 accelerated command trials passed the 2× target.** Passing requires the complete input, average rate of at least 2×, p95 at or below 16.67 ms and maximum accumulated delay at or below 16.67 ms. The rate compares simulated seconds with elapsed wall seconds.

After each new timed command replay, the benchmark saved its last control snapshot. **160 of 161 snapshots matched the corresponding stock trace byte for byte** across 14,559 control state values. These checks cover joint positions and velocities, contact readings, object poses and velocities. They also verify the final outcome. At an episode boundary, both runs use the same automatic reset convention. The full 240 Hz traces above provide the checks within each trajectory.

- Current accelerator matched 155 of 155 final states across 14,035 control values.
- Plain Isaac Sim matched 4 of 4 final states across 345 control values.
- Previous accelerator, 29385ef matched 1 of 2 final states across 179 control values.

Previous accelerator, loaded bottle opening differed in 12 fields. The list of fields, counts and maximum differences is in `results.json` under `final_snapshots.runs.oldturn.changed`.


| Command replay | Rate | p95 ms | Max ms | Late at 1× | 2× delay ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock Isaac Sim, Press seed 0 | 0.119× | 304.92 | 307.30 | 361 | 95,007.89 |
| Previous accelerator, direct press seed 0 | 0.515× | 167.62 | 170.65 | 103 | 17,327.37 |
| Press seed 0 | 2.445× | 15.07 | 15.18 | 0 | 0.00 |
| Stock Isaac Sim, Bottle opening with contact at 8.6 degrees | 0.111× | 321.20 | 339.93 | 2,112 | 601,713.20 |
| Previous accelerator, loaded bottle opening | 1.046× | 35.49 | 170.61 | 277 | 32,120.31 |
| Bottle opening with contact at 8.6 degrees | 2.065× | 18.31 | 24.93 | 0 | 340.11 |
| Press seed 1 | 2.434× | 15.18 | 15.35 | 0 | 0.00 |
| Press seed 2 | 2.438× | 15.18 | 15.48 | 0 | 0.00 |
| Bottle slip and recovery at 5.5 degrees | 2.035× | 18.79 | 25.11 | 0 | 634.54 |
| Original bottle opening | 2.085× | 17.74 | 24.86 | 0 | 146.77 |
| Tight bottle with contact at 8.6 degrees | 1.846× | 20.38 | 27.47 | 0 | 3,564.90 |
| Breakaway, centered regrasp and opening | 1.832× | 20.52 | 27.33 | 0 | 4,295.22 |
| Separate impacts at links 4 and 5 | 2.479× | 15.07 | 15.38 | 0 | 0.00 |
| Two simultaneous fingertip pairs | 2.429× | 15.95 | 16.08 | 0 | 0.00 |
| Right-handed opening, seed 3 | 2.081× | 18.16 | 24.89 | 0 | 299.17 |
| Right-handed turn with arm contact at 8 degrees | 2.051× | 19.06 | 24.98 | 0 | 596.95 |
| Rapid reversal during gripper slew | 2.246× | 17.18 | 17.87 | 0 | 16.90 |
| Nested grippers with a role swap | 2.301× | 17.03 | 17.17 | 0 | 19.95 |
| Tight tube opening | 1.873× | 19.96 | 28.20 | 0 | 4,145.60 |
| Tube lift, corrected seed 21 approach | 2.320× | 16.43 | 26.15 | 0 | 9.48 |
| Wrist self-contact and release | 2.305× | 19.52 | 20.74 | 0 | 205.46 |
| Bottle lift | 2.307× | 16.03 | 24.53 | 0 | 7.87 |
| Tube pick and place | 2.187× | 16.58 | 28.23 | 0 | 11.57 |
| Bottle pick and place | 2.199× | 16.15 | 26.21 | 0 | 9.54 |
| Tube opening | 2.057× | 18.10 | 26.27 | 0 | 361.28 |
| Direct finger contact during tube opening | 2.043× | 18.95 | 26.32 | 0 | 556.05 |
| One jaw on neck, cap and opposing finger | 1.950× | 19.88 | 25.51 | 0 | 1,934.49 |
| Tight tube with a direct finger collision | 1.831× | 21.33 | 28.07 | 0 | 3,794.15 |
| Tight bottle with three loads on one jaw during breakaway | 1.736× | 22.90 | 27.24 | 0 | 6,637.24 |
| Tight tube near miss with a 1 mm higher grip | 1.801× | 21.83 | 23.60 | 0 | 4,455.72 |
| Tight tube rim, cap and opposite finger under the seal brake | 1.772× | 21.97 | 28.43 | 0 | 5,496.52 |
| Tube lift seed 0 | 2.319× | 16.76 | 26.31 | 0 | 9.65 |
| Rim catch and regrasp | 1.772× | 22.84 | 27.64 | 0 | 5,769.19 |
| 9 degree slip | 1.967× | 19.85 | 20.73 | 0 | 1,723.26 |
| Jammed prefix | 1.910× | 23.08 | 24.26 | 0 | 1,282.05 |

- Direct press ran at a median 2.444×. This was 4.74 times as fast as the previous accelerator and 20.51 times as fast as plain Isaac Sim.
- Loaded 8.6° bottle turn ran at a median 2.063×. This was 1.97 times as fast as the previous accelerator and 18.66 times as fast as plain Isaac Sim.

For the previous accelerator measurements, the same benchmark loaded the native binaries built from `29385ef` with both new switches off. The new build enabled arm contacts. Each previous-build and stock baseline ran once in a fresh process. All three configurations used identical commands and matched the task, seed, step count and outcome. The table shows the first new run. The ratios use the median of three new runs.

### What changed during the loaded bottle opening?

A separate replay with the previous accelerator compared 18,881,365 values across 92 fields to the same stock turn. 608,685 values in 48 fields differed. Plain Isaac Sim showed 63 loaded arm contact steps, starting at sample 6,761, and the previous accelerator showed 63. The load classification differed at 0 samples. All sample numbers in this section start at zero.

The first changed physics reading was sample 15,741 in `physics.cap.transform`, `physics.cap.velocity`, `physics.cross_gripper_left.friction`, `physics.cross_gripper_left.normal`, `physics.cross_gripper_right.friction`, `physics.cross_gripper_right.normal`, `physics.left.joints`, `physics.left.links`, `physics.left.speeds`, `physics.left.velocities`, `physics.left.wrenches`, `physics.left_contact_fixed.friction`, `physics.left_contact_fixed.normal`, `physics.left_contact_fixed.pair_friction`, `physics.left_contact_fixed.pair_normal`, `physics.left_contact_moving.friction`, `physics.left_contact_moving.normal`, `physics.left_contact_moving.pair_friction`, `physics.left_contact_moving.pair_normal`, `physics.right.joints`, `physics.right.links`, `physics.right.speeds`, `physics.right.velocities`, `physics.right.wrenches`, `physics.right_contact_fixed.friction`, `physics.right_contact_fixed.normal`, `physics.right_contact_fixed.pair_friction`, `physics.right_contact_fixed.pair_normal`, `physics.right_contact_moving.friction`, `physics.right_contact_moving.normal`, `physics.right_contact_moving.pair_friction`, `physics.right_contact_moving.pair_normal`, `physics.vessel.transform`, `physics.vessel.velocity`.

Joint or rigid body motion first differed at sample 15,741. Across the entire opening the largest cap position error was 75.70 µm. The largest cap orientation error was 0.157854°.

The separate trace reproduced the previous accelerator’s untraced final snapshot exactly.

The previous runtime has no per-step contact counters. The replay omitted that counter query and left the sensor reads unchanged. The current build’s full replay used the same 2,112 commands and matched stock, including the motion of both arms, the cap and the vessel. The two builds performed the same task, with different numerical fidelity.

### Speed relative to stock Isaac Sim

Each row compares one stock run with the median of three accelerated runs on this machine. All four processes use identical commands, task, seed and step count and reach the same outcome. Rates show simulated time divided by wall time. Speedup compares the two rates.

| Replay | Commands | Stock rate | Accelerated rate | Speedup | Stock p95 ms | Accelerated p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 361 | 0.119× | 2.444× | 20.51× | 304.92 | 15.08 |
| Bottle opening with contact at 8.6 degrees | 2,112 | 0.111× | 2.063× | 18.66× | 321.20 | 18.32 |
| Jammed prefix | 800 | 0.108× | 1.910× | 17.62× | 345.47 | 23.08 |
| Rim catch and regrasp | 2,395 | 0.108× | 1.775× | 16.47× | 340.58 | 22.83 |

### Speed on commands with arm contact

A command counts as loaded if any opposing arm links exerted more than 0.5 N in at least one of the eight stock physics steps. The other commands include object contact without arm contact. Each row compares a single baseline to the mean of the three new runs at exactly those command indices. Signed savings exclude time between commands and the final synchronization. Negative savings mean a slowdown.

| Workload | Baseline | Loaded commands | Baseline ms per loaded command | New ms per loaded command | Loaded speedup | Saved on loaded commands (s) | Saved on all other commands (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | Plain Isaac Sim | 101 | 301.84 | 15.00 | 20.12× | 28.971 | 67.120 |
| Press seed 0 | Accelerator 29385ef | 101 | 165.23 | 15.00 | 11.01× | 15.173 | 3.237 |
| Bottle opening with contact at 8.6 degrees | Plain Isaac Sim | 9 | 332.21 | 19.36 | 17.16× | 2.816 | 599.955 |
| Bottle opening with contact at 8.6 degrees | Accelerator 29385ef | 9 | 169.15 | 19.36 | 8.74× | 1.348 | 31.830 |
| Rim catch and regrasp | Plain Isaac Sim | 10 | 351.65 | 23.54 | 14.94× | 3.281 | 692.643 |
| Jammed prefix | Plain Isaac Sim | 10 | 348.92 | 23.50 | 14.85× | 3.254 | 228.779 |

### Which trials share commands?

The 33 fresh command sequences include 46,798 control commands. Counting each exact history once gives 40,158 distinct command histories. The 31 timed workloads cover 40,024 distinct histories across 45,063 commands per run. An identical history requires the same task, seed and every command from the start through the current step, including the sign of zero.

Across 27 pairs of recordings, the common data matched through the last identical command. This comparison runs separately on stock and accelerated traces. It includes the initial state, every shared physics field, actions and outcomes. The independent stock versus accelerated comparisons above still count each full run.

- `center.npz` and `regrip.npz` share 800 commands and 7,158,485 identical values across 93 fields on each backend. 12 of those commands include arm contact.
- `jam.npz` and `recover.npz` share 800 commands and 7,158,485 identical values across 93 fields on each backend. 10 of those commands include arm contact.
  Across the six unpaced runs, 524 commands exceeded 16.67 ms every time. Of those, 10 included arm contact and 514 did not. 276 commands met the budget every time.

### Repeat timing across processes

**9 of 31 workloads passed all three launches.** Across all launches, 27 of 93 passed. The first pass appears above. The second pass used the reverse order, and the third repeated the original order. Each cell below includes all three launches of the same recorded commands.

The host shell stopped during the third tight tube trial with direct finger contact. The simulator container kept running. The complete benchmark line and exit status were recovered from that same container. All 1,963 commands were included, the final-state hash matched, and the 2× failure was retained.

The same timings fit **1.40×** across all three runs of every workload. The last column gives the highest rate that met the wall time, p95 and backlog checks for each workload, evaluated in steps of 0.01×. These are estimates from the unpaced runs. They do not measure wake-up delays or guarantee future timings.

| Command replay | 2× passes | Rate range | p95 range, ms | Worst 2× delay, ms | Estimated rate across all three |
| --- | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 3/3 | 2.427–2.445× | 15.07–15.18 | 0.00 | 2.19× |
| Press seed 1 | 3/3 | 2.434–2.439× | 15.15–15.18 | 0.00 | 2.19× |
| Press seed 2 | 3/3 | 2.433–2.438× | 15.18–15.21 | 0.00 | 2.19× |
| Bottle slip and recovery at 5.5 degrees | 0/3 | 2.025–2.035× | 18.79–18.84 | 748.06 | 1.66× |
| Original bottle opening | 0/3 | 2.084–2.085× | 17.71–17.74 | 146.77 | 1.87× |
| Bottle opening with contact at 8.6 degrees | 0/3 | 2.057–2.065× | 18.31–18.37 | 362.58 | 1.80× |
| Tight bottle with contact at 8.6 degrees | 0/3 | 1.846–1.850× | 20.34–20.39 | 3,582.52 | 1.58× |
| Breakaway, centered regrasp and opening | 0/3 | 1.832–1.834× | 20.48–20.58 | 4,295.22 | 1.56× |
| Separate impacts at links 4 and 5 | 3/3 | 2.466–2.479× | 15.07–15.16 | 0.00 | 2.19× |
| Two simultaneous fingertip pairs | 3/3 | 2.429–2.432× | 15.94–15.95 | 0.00 | 2.08× |
| Right-handed opening, seed 3 | 0/3 | 2.065–2.081× | 18.13–18.27 | 382.92 | 1.80× |
| Right-handed turn with arm contact at 8 degrees | 0/3 | 2.051–2.059× | 19.01–19.07 | 596.95 | 1.74× |
| Rapid reversal during gripper slew | 0/3 | 2.246–2.261× | 17.02–17.18 | 16.90 | 1.93× |
| Nested grippers with a role swap | 0/3 | 2.291–2.301× | 17.03–17.12 | 23.54 | 1.94× |
| Tight tube opening | 0/3 | 1.871–1.874× | 19.96–20.04 | 4,172.26 | 1.63× |
| Tube lift, corrected seed 21 approach | 3/3 | 2.320–2.335× | 16.31–16.45 | 9.48 | 2.02× |
| Wrist self-contact and release | 0/3 | 2.305–2.312× | 19.40–19.52 | 205.46 | 1.70× |
| Bottle lift | 3/3 | 2.307–2.319× | 15.94–16.03 | 7.98 | 2.07× |
| Tube pick and place | 3/3 | 2.187–2.188× | 16.58–16.59 | 11.62 | 2.00× |
| Bottle pick and place | 3/3 | 2.198–2.203× | 16.13–16.16 | 10.02 | 2.06× |
| Tube opening | 0/3 | 2.057–2.060× | 18.10–18.18 | 377.91 | 1.81× |
| Direct finger contact during tube opening | 0/3 | 2.041–2.043× | 18.95–18.97 | 571.06 | 1.72× |
| One jaw on neck, cap and opposing finger | 0/3 | 1.950–1.957× | 19.82–19.88 | 1,934.49 | 1.67× |
| Tight tube with a direct finger collision | 0/3 | 1.826–1.831× | 21.33–21.41 | 3,882.82 | 1.52× |
| Tight bottle with three loads on one jaw during breakaway | 0/3 | 1.724–1.736× | 22.90–23.19 | 6,923.56 | 1.43× |
| Tight tube near miss with a 1 mm higher grip | 0/3 | 1.801–1.810× | 21.70–21.83 | 4,455.72 | 1.52× |
| Tight tube rim, cap and opposite finger under the seal brake | 0/3 | 1.772–1.779× | 21.81–21.97 | 5,496.52 | 1.50× |
| Tube lift seed 0 | 0/3 | 2.319–2.321× | 16.73–16.76 | 9.65 | 1.98× |
| Rim catch and regrasp | 0/3 | 1.772–1.778× | 22.79–22.84 | 5,769.19 | 1.40× |
| 9 degree slip | 0/3 | 1.966–1.968× | 19.85–19.89 | 1,755.57 | 1.67× |
| Jammed prefix | 0/3 | 1.908–1.914× | 23.05–23.09 | 1,290.18 | 1.44× |

### Which commands ran over budget repeatedly?

Across 45,063 matched commands, 20,402 stayed within 16.67 ms in all three unpaced runs. 465 exceeded it once, 285 twice and **23,911 in all three runs**. Of those last commands, 23,844 also took longer than 16.67 ms in a separate paced run. This uses the time spent executing each command, independent of lateness carried over from earlier commands.

Taking the fastest observed time at each command and excluding final waits still missed at least one 2× check on 22 of 31 workloads. This optimistic calculation can combine times from different runs. It gives no guarantee that a workload could achieve that schedule.

| Five longest recurring slow intervals | First command | Last command | Consecutive commands | Excess even at fastest observed times, ms |
| --- | ---: | ---: | ---: | ---: |
| Tight tube opening | 303 | 3022 | 2720 | 4027.81 |
| Breakaway, centered regrasp and opening | 277 | 2395 | 2119 | 4137.08 |
| Rim catch and regrasp | 277 | 2395 | 2119 | 5533.71 |
| Tight bottle with three loads on one jaw during breakaway | 313 | 2296 | 1984 | 6629.91 |
| Tight bottle with contact at 8.6 degrees | 277 | 2112 | 1836 | 3486.15 |

On the 21 workloads with a separate contact trace, each command belongs to exactly one group. An arm contact takes priority when both kinds of contact occur. These counts show an association with load. They do not isolate solver time.

| Contact during command | Commands | Over budget on all three unpaced runs | Also over on paced run |
| --- | ---: | ---: | ---: |
| Between arms | 1,762 | 1,324 | 1,324 |
| Object only | 23,138 | 18,096 | 18,056 |
| Neither recorded load | 6,752 | 180 | 180 |

### Identical actuator targets under different seal settings

Each pair used the same reset seed and exactly the same actuator bytes through the shorter run. The ordinary tube opening lasted one command longer than its tight counterpart. All six openings succeeded and matched their respective stock runs. The angle columns show the final sample before the tight seal first disengaged. Each of these seals released once, on twist.

| Task pair | Shared commands | Last braked sample | Ordinary twist (°) | Tight twist (°) | Peak gap before release (°) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bottle, 8.6° tilt | 2,112 | 6,203 | 8.0488 | 8.0348 | 0.0311 |
| Tube, finger collision | 1,963 | 3,825 | 8.0618 | 8.0866 | 0.1846 |
| Tube opening | 3,022 | 9,291 | 8.3021 | 8.0154 | 0.5482 |

Timing uses the same command indices, excluding the final common command because one or both tasks terminate there. The first interval includes every command with any positive seal limit in the tight run. All remaining commands have zero limit. The reported means pool three unpaced runs. Changes include the different contacts and other task logic.

| Task pair | Seal interval | Commands | Ordinary mean (ms) | Tight mean (ms) | Change (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bottle, 8.6° tilt | Through release | 776 | 15.207 | 16.642 | +1.435 |
| Bottle, 8.6° tilt | After release | 1,335 | 16.716 | 18.850 | +2.133 |
| Tube, finger collision | Through release | 479 | 14.463 | 15.664 | +1.201 |
| Tube, finger collision | After release | 1,483 | 16.915 | 19.048 | +2.133 |
| Tube opening | Through release | 1,162 | 15.598 | 16.901 | +1.303 |
| Tube opening | After release | 1,859 | 16.552 | 18.353 | +1.800 |

### Which loads coincided with slow commands?

The 23 timed inputs with individual pair forces include two additional runs without a required collision. Each of their 36,821 commands belongs to the first applicable row. A load requires more than 0.5 N of normal force. The grip rows require simultaneous loads in a single 240 Hz step. The late column counts actual missed deadlines on the 60 Hz schedule, including delays carried from earlier commands. The other columns use command execution time alone.

| Group | Commands | p95 (ms) | Over budget on all three | Also over on paced run | Share of excess time | Late on paced run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arm contact | 1,762 | 23.14 | 1,324 | 1,324 | 10.7% | 1,325 |
| Four-jaw grip | 15,988 | 21.45 | 13,719 | 13,678 | 65.3% | 15,861 |
| Partial opposing grip | 1,032 | 22.97 | 1,007 | 1,007 | 6.5% | 1,032 |
| Other grip | 10,691 | 18.86 | 6,569 | 6,559 | 17.0% | 8,451 |
| Neither load | 7,348 | 14.56 | 189 | 189 | 0.5% | 298 |

Arm contact takes precedence over every object load. Within that first group, 732 commands had a step with both arms in contact, both jaws of one hand on the vessel and both opposing jaws on the cap. Of these, 732 took longer than 16.67 ms on all three unpaced runs and 732 also ran long during scheduled playback.

The four-jaw group requires the same grip without any arm collision during the command. A partial grip needs at least one loaded jaw on each hand, with opposite hands loading the cap and vessel. The remaining groups distinguish other jaw loads on the objects from commands without any of these measured loads. Other types of collision may still occur. The excess time sums the amount by which individual command durations exceeded 16.67 ms, pooled over three unpaced runs.

| Input | Slow commands on all three runs | Arm contact | Four-jaw grip without arm contact | Partial grip | Other grip | Neither load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bottle slip and recovery at 5.5 degrees | 847 | 13 | 779 | 10 | 45 | 0 |
| Bottle opening with contact at 8.6 degrees | 635 | 9 | 615 | 0 | 11 | 0 |
| Tight bottle with contact at 8.6 degrees | 1,836 | 8 | 1,062 | 12 | 746 | 8 |
| Breakaway, centered regrasp and opening | 2,119 | 12 | 1,239 | 6 | 854 | 8 |
| Right-handed opening, seed 3 | 488 | 0 | 482 | 0 | 6 | 0 |
| Right-handed turn with arm contact at 8 degrees | 650 | 5 | 635 | 0 | 10 | 0 |
| Rapid reversal during gripper slew | 89 | 86 | 0 | 0 | 0 | 3 |
| Nested grippers with a role swap | 106 | 98 | 0 | 0 | 0 | 8 |
| Tight tube opening | 2,720 | 0 | 1,459 | 3 | 1,249 | 9 |
| Direct finger contact during tube opening | 829 | 44 | 693 | 21 | 68 | 3 |
| One jaw on neck, cap and opposing finger | 1,517 | 124 | 780 | 262 | 351 | 0 |
| Tight tube with a direct finger collision | 1,626 | 128 | 915 | 35 | 513 | 35 |
| Tight bottle with three loads on one jaw during breakaway | 1,984 | 463 | 829 | 158 | 525 | 9 |
| Tight tube near miss with a 1 mm higher grip | 1,716 | 132 | 983 | 47 | 511 | 43 |
| Tight tube rim, cap and opposite finger under the seal brake | 1,916 | 147 | 1,005 | 200 | 517 | 47 |
| Rim catch and regrasp | 2,119 | 10 | 1,249 | 122 | 730 | 8 |
| 9 degree slip | 1,087 | 35 | 887 | 79 | 86 | 0 |
| Jammed prefix | 524 | 10 | 107 | 52 | 347 | 8 |

### Measured 2× playback

Each of the 31 additional runs used a 60 Hz clock. The controller waited only when it was ahead and retained every command, even after a missed deadline. This includes OS wake-up delay. **5 runs met every deadline**, and **9 kept peak lateness within one period** (16.67 ms). These measurements are separate from the three unpaced attempts.

Of the 9 workloads that passed all three unpaced runs, 8 also kept peak lateness within one period during 60 Hz playback. Of those, 5 met every playback deadline.

All three unpaced passes and no late playback commands were observed for Press seed 0, Press seed 1, Press seed 2, Separate impacts at links 4 and 5, Two simultaneous fingertip pairs.

The `command-timings.csv` table in the report aligns all 45,063 commands with their three unpaced measurements, scheduled results and available contact and solver labels. Use the stock trace name and command number to match individual impulses in `contact-impulses.csv`.

The initial reset precedes timing. An episode-ending command includes the automatic reset inside Isaac Lab. Among the 93 unpaced trials, 60 reached an episode ending. Those final commands took 24.41–28.50 ms. The last command took the most time in 60 of those trials. In 59 of the 60 trials whose final command exceeded the 2× budget, at least one earlier command also ran over budget. These times include the entire step, so they cannot isolate the reset itself.

**Tube pick and place** passed the unpaced tests and exceeded one period of lateness in scheduled playback. The interval started at command 457 and peaked at 19.51 ms late on command 480. It recovered at command 534. Through that peak, command execution averaged 17.47 ms. The median duration at each of those commands across the three unpaced runs averaged 16.18 ms.

Each miss counts once. **24,307** commands took longer than a full period. In **5,861** other cases, the preceding finish already left too little time. For the remaining **61**, a delay between the earliest possible and actual start put completion past the deadline. The table reports these counts in that order. The last category can include both loop overhead and wake-up delays.

| Command replay | Commands | Late | Work / prior / start | Over one period | p95 lag, ms | Peak lag, ms | Worst command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 361 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Press seed 1 | 361 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Press seed 2 | 361 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Bottle slip and recovery at 5.5 degrees | 2,112 | 1,414 | 883 / 527 / 4 | 1,334 | 656.25 | 663.54 | 1732 |
| Original bottle opening | 2,112 | 1,116 | 512 / 596 / 8 | 635 | 130.77 | 149.46 | 902 |
| Bottle opening with contact at 8.6 degrees | 2,112 | 1,430 | 662 / 764 / 4 | 1,334 | 324.74 | 343.36 | 1283 |
| Tight bottle with contact at 8.6 degrees | 2,112 | 1,836 | 1,836 / 0 / 0 | 1,815 | 3,450.59 | 3,696.46 | 2112 |
| Breakaway, centered regrasp and opening | 2,395 | 2,119 | 2,119 / 0 / 0 | 2,095 | 3,872.13 | 4,146.28 | 2395 |
| Separate impacts at links 4 and 5 | 446 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Two simultaneous fingertip pairs | 281 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Right-handed opening, seed 3 | 2,147 | 1,292 | 529 / 755 / 8 | 1,014 | 279.26 | 292.23 | 1334 |
| Right-handed turn with arm contact at 8 degrees | 2,147 | 1,458 | 666 / 790 / 2 | 1,340 | 542.93 | 561.26 | 1314 |
| Rapid reversal during gripper slew | 391 | 103 | 91 / 12 / 0 | 6 | 13.11 | 17.97 | 298 |
| Nested grippers with a role swap | 801 | 125 | 106 / 18 / 1 | 35 | 15.67 | 23.49 | 295 |
| Tight tube opening | 3,022 | 2,720 | 2,720 / 0 / 0 | 2,708 | 3,974.41 | 4,252.13 | 3022 |
| Tube lift, corrected seed 21 approach | 372 | 3 | 3 / 0 / 0 | 0 | 0.00 | 9.46 | 372 |
| Wrist self-contact and release | 350 | 128 | 73 / 55 / 0 | 117 | 172.27 | 199.06 | 216 |
| Bottle lift | 440 | 2 | 2 / 0 / 0 | 0 | 0.00 | 7.86 | 440 |
| Tube pick and place | 721 | 115 | 42 / 63 / 10 | 12 | 11.63 | 19.51 | 480 |
| Bottle pick and place | 859 | 5 | 2 / 0 / 3 | 0 | 0.00 | 9.55 | 859 |
| Tube opening | 3,023 | 1,844 | 586 / 1,249 / 9 | 1,491 | 331.12 | 362.46 | 1601 |
| Direct finger contact during tube opening | 1,963 | 1,577 | 937 / 633 / 7 | 1,509 | 604.24 | 613.34 | 1464 |
| One jaw on neck, cap and opposing finger | 1,979 | 1,561 | 1,527 / 31 / 3 | 1,525 | 1,864.13 | 1,936.69 | 1979 |
| Tight tube with a direct finger collision | 1,963 | 1,649 | 1,626 / 23 / 0 | 1,637 | 3,634.98 | 3,859.95 | 1963 |
| Tight bottle with three loads on one jaw during breakaway | 2,296 | 1,984 | 1,984 / 0 / 0 | 1,975 | 6,657.21 | 6,946.65 | 2296 |
| Tight tube near miss with a 1 mm higher grip | 2,030 | 1,716 | 1,716 / 0 / 0 | 1,704 | 4,200.57 | 4,440.58 | 2030 |
| Tight tube rim, cap and opposite finger under the seal brake | 2,234 | 1,921 | 1,916 / 5 / 0 | 1,912 | 5,175.10 | 5,439.84 | 2234 |
| Tube lift seed 0 | 365 | 49 | 24 / 24 / 1 | 0 | 2.46 | 9.73 | 365 |
| Rim catch and regrasp | 2,395 | 2,119 | 2,119 / 0 / 0 | 2,095 | 5,447.07 | 5,769.67 | 2395 |
| 9 degree slip | 2,112 | 1,419 | 1,102 / 316 / 1 | 1,334 | 1,714.54 | 1,760.62 | 2112 |
| Jammed prefix | 800 | 524 | 524 / 0 / 0 | 498 | 1,029.00 | 1,285.89 | 800 |

### Measured 1.30× playback

Choose 95% of the slowest three-run limit across all workloads. Round down to a multiple of 0.05× and keep the result between 1× and 1.95×. Use one fresh process for each scheduled playback and keep every command.

The 39 Hz schedule gives each command 25.64 ms. Across 31 fresh processes, 16 finished every command by its deadline and 31 stayed within one period of delay throughout. In total, 15 of 45,063 commands finished late. To reproduce the cadence, use `--pace-rate 1.30 --report-ticks --require-realtime`.

Each miss counts once. **15** commands took longer than a full period. In **0** other cases, the preceding finish already left too little time. For the remaining **0**, a delay between the earliest possible and actual start put completion past the deadline. The table reports these counts in that order. The last category can include both loop overhead and wake-up delays.

| Command replay | Commands | Late | Work / prior / start | Over one period | p95 lag, ms | Peak lag, ms | Worst command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 361 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Press seed 1 | 361 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Press seed 2 | 361 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Bottle slip and recovery at 5.5 degrees | 2,112 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Original bottle opening | 2,112 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Bottle opening with contact at 8.6 degrees | 2,112 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Tight bottle with contact at 8.6 degrees | 2,112 | 1 | 1 / 0 / 0 | 0 | 0.00 | 1.98 | 2112 |
| Breakaway, centered regrasp and opening | 2,395 | 1 | 1 / 0 / 0 | 0 | 0.00 | 1.71 | 2395 |
| Separate impacts at links 4 and 5 | 446 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Two simultaneous fingertip pairs | 281 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Right-handed opening, seed 3 | 2,147 | 1 | 1 / 0 / 0 | 0 | 0.00 | 0.75 | 2147 |
| Right-handed turn with arm contact at 8 degrees | 2,147 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Rapid reversal during gripper slew | 391 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Nested grippers with a role swap | 801 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Tight tube opening | 3,022 | 1 | 1 / 0 / 0 | 0 | 0.00 | 2.76 | 3022 |
| Tube lift, corrected seed 21 approach | 372 | 1 | 1 / 0 / 0 | 0 | 0.00 | 0.66 | 372 |
| Wrist self-contact and release | 350 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Bottle lift | 440 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Tube pick and place | 721 | 1 | 1 / 0 / 0 | 0 | 0.00 | 2.74 | 721 |
| Bottle pick and place | 859 | 1 | 1 / 0 / 0 | 0 | 0.00 | 0.58 | 859 |
| Tube opening | 3,023 | 1 | 1 / 0 / 0 | 0 | 0.00 | 1.79 | 3023 |
| Direct finger contact during tube opening | 1,963 | 1 | 1 / 0 / 0 | 0 | 0.00 | 2.02 | 1963 |
| One jaw on neck, cap and opposing finger | 1,979 | 1 | 1 / 0 / 0 | 0 | 0.00 | 0.27 | 1979 |
| Tight tube with a direct finger collision | 1,963 | 1 | 1 / 0 / 0 | 0 | 0.00 | 2.89 | 1963 |
| Tight bottle with three loads on one jaw during breakaway | 2,296 | 1 | 1 / 0 / 0 | 0 | 0.00 | 1.98 | 2296 |
| Tight tube near miss with a 1 mm higher grip | 2,030 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Tight tube rim, cap and opposite finger under the seal brake | 2,234 | 1 | 1 / 0 / 0 | 0 | 0.00 | 3.10 | 2234 |
| Tube lift seed 0 | 365 | 1 | 1 / 0 / 0 | 0 | 0.00 | 1.62 | 365 |
| Rim catch and regrasp | 2,395 | 1 | 1 / 0 / 0 | 0 | 0.00 | 2.12 | 2395 |
| 9 degree slip | 2,112 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |
| Jammed prefix | 800 | 0 | 0 / 0 / 0 | 0 | 0.00 | 0.00 | — |

### How many deadlines fell at an episode ending?

| Playback | Ordinary commands | Ordinary late | Episode endings | Endings late | Runs late only at the ending |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2.00× | 45,043 | 30,209 | 20 | 20 | 0 |
| 1.30× | 45,043 | 0 | 20 | 15 | 15 |

An ordinary command is any command that did not end the task. These include the final commands of unfinished probes. A late finish can include delay from earlier work. Every timing above retains the episode-ending command.


### Timing during arm contact

For each command, the separate stock trace identifies whether the arms loaded one another above 0.5 N during any of its eight steps. The two groups use the same input hashes and seeds across launches. Times pool the three unpaced trials. Each command contributes the time it took beyond 16.67 ms, or zero if it finished sooner. The contact share is the fraction of this excess time that occurred on commands with arm contact. A dash means all commands were within budget. The last columns count late completions on the separate 2× schedule, where delay can carry over between commands. Changes in other contacts can also affect timing.

| Input | Contact p95 (ms) | Other p95 (ms) | Contact share of excess time | Over 16.67 ms during contact | Over 16.67 ms otherwise | Paced late during contact | Paced late otherwise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 15.21 | 13.36 | — | 0/303 | 0/780 | 0/101 | 0/260 |
| Press seed 1 | 15.23 | 13.34 | — | 0/303 | 0/780 | 0/101 | 0/260 |
| Press seed 2 | 15.33 | 13.40 | — | 0/303 | 0/780 | 0/101 | 0/260 |
| Bottle slip and recovery at 5.5 degrees | 20.51 | 18.74 | 5.2% | 39/39 | 2625/6297 | 13/13 | 1401/2099 |
| Bottle opening with contact at 8.6 degrees | 19.88 | 18.28 | 4.9% | 27/27 | 2010/6309 | 9/9 | 1421/2103 |
| Tight bottle with contact at 8.6 degrees | 22.36 | 20.33 | 1.2% | 24/24 | 5484/6312 | 8/8 | 1828/2104 |
| Breakaway, centered regrasp and opening | 23.09 | 20.46 | 1.6% | 36/36 | 6321/7149 | 12/12 | 2107/2383 |
| Separate impacts at links 4 and 5 | 15.22 | 13.40 | — | 0/225 | 0/1113 | 0/75 | 0/371 |
| Two simultaneous fingertip pairs | 16.01 | 13.33 | — | 0/177 | 0/666 | 0/59 | 0/222 |
| Right-handed turn with arm contact at 8 degrees | 19.76 | 19.02 | 2.0% | 15/15 | 2113/6426 | 5/5 | 1453/2142 |
| Rapid reversal during gripper slew | 17.22 | 14.33 | 94.6% | 258/261 | 10/912 | 87/87 | 16/304 |
| Nested grippers with a role swap | 17.17 | 14.27 | 92.6% | 294/294 | 24/2109 | 98/98 | 27/703 |
| Direct finger contact during tube opening | 20.35 | 18.74 | 15.8% | 132/132 | 2441/5757 | 44/44 | 1533/1919 |
| One jaw on neck, cap and opposing finger | 20.23 | 19.72 | 17.2% | 372/372 | 4203/5565 | 124/124 | 1437/1855 |
| Tight tube with a direct finger collision | 22.61 | 20.90 | 14.8% | 384/384 | 4494/5505 | 128/128 | 1521/1835 |
| Tight bottle with three loads on one jaw during breakaway | 23.56 | 22.64 | 31.3% | 1389/1389 | 4563/5499 | 463/463 | 1521/1833 |
| Tight tube near miss with a 1 mm higher grip | 22.64 | 21.40 | 13.7% | 396/396 | 4754/5694 | 132/132 | 1584/1898 |
| Tight tube rim, cap and opposite finger under the seal brake | 23.09 | 21.45 | 13.5% | 441/441 | 5307/6261 | 147/147 | 1774/2087 |
| Rim catch and regrasp | 24.12 | 22.79 | 1.2% | 30/30 | 6327/7155 | 10/10 | 2109/2385 |
| 9 degree slip | 20.42 | 19.83 | 6.2% | 105/105 | 3192/6231 | 35/35 | 1384/2077 |
| Jammed prefix | 24.05 | 23.02 | 5.3% | 30/30 | 1542/2370 | 10/10 | 514/790 |

The next table separates finger loads on the cap or vessel above 0.5 N from commands with neither measured load. Both groups exclude commands with arm contact. Other collisions can still occur. Each percentage uses the total excess time across all commands on that input. A dash indicates an empty group or zero total excess time.

| Input | Finger load commands | p95 (ms) | Share of excess time | Neither (commands) | p95 (ms) | Share of excess time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 0 | — | — | 260 | 13.36 | — |
| Press seed 1 | 0 | — | — | 260 | 13.34 | — |
| Press seed 2 | 0 | — | — | 260 | 13.40 | — |
| Bottle slip and recovery at 5.5 degrees | 1,816 | 18.80 | 94.8% | 283 | 13.54 | 0.0% |
| Bottle opening with contact at 8.6 degrees | 1,820 | 18.37 | 95.1% | 283 | 13.61 | 0.0% |
| Tight bottle with contact at 8.6 degrees | 1,820 | 20.44 | 98.7% | 284 | 14.78 | 0.2% |
| Breakaway, centered regrasp and opening | 2,099 | 20.55 | 98.3% | 284 | 15.86 | 0.1% |
| Separate impacts at links 4 and 5 | 0 | — | — | 371 | 13.40 | — |
| Two simultaneous fingertip pairs | 0 | — | — | 222 | 13.33 | — |
| Right-handed turn with arm contact at 8 degrees | 1,857 | 19.10 | 98.0% | 285 | 13.20 | 0.0% |
| Rapid reversal during gripper slew | 0 | — | — | 304 | 14.33 | 5.4% |
| Nested grippers with a role swap | 0 | — | — | 703 | 14.27 | 7.4% |
| Direct finger contact during tube opening | 1,545 | 18.84 | 84.2% | 374 | 16.11 | 0.0% |
| One jaw on neck, cap and opposing finger | 1,542 | 19.79 | 82.8% | 313 | 13.23 | 0.0% |
| Tight tube with a direct finger collision | 1,463 | 21.06 | 84.0% | 372 | 17.93 | 1.2% |
| Tight bottle with three loads on one jaw during breakaway | 1,512 | 22.75 | 68.5% | 321 | 14.23 | 0.2% |
| Tight tube near miss with a 1 mm higher grip | 1,541 | 21.51 | 84.9% | 357 | 18.04 | 1.4% |
| Tight tube rim, cap and opposite finger under the seal brake | 1,722 | 21.56 | 84.9% | 365 | 18.60 | 1.6% |
| Rim catch and regrasp | 2,101 | 22.84 | 98.7% | 284 | 14.44 | 0.1% |
| 9 degree slip | 1,794 | 19.86 | 93.8% | 283 | 13.61 | 0.0% |
| Jammed prefix | 506 | 23.11 | 94.2% | 284 | 14.46 | 0.4% |

### How much faster would loaded commands need to run?

On 14 of 21 instrumented workloads, assigning zero time to every command with arm contact still left at least one run outside the 2× budget. Each estimate below changes one group at a time and keeps the remaining commands and overhead unchanged. It gives the smallest uniform cut in whole command durations that would pass average rate, p95 and backlog in all three unpaced measurements. The two contact groups can overlap.

The calculation uses increments of 0.1 percentage points. *Insufficient* means even reducing every selected duration to zero fails at least one check. An em dash marks an empty group. These are estimates from recorded timings. A solver change may affect only part of a command.

| Workload | Arm contact | Finger on cap or vessel | Either contact | Every command |
| --- | ---: | ---: | ---: | ---: |
| Press seed 0 | 0.0% | — | 0.0% | 0.0% |
| Press seed 1 | 0.0% | — | 0.0% | 0.0% |
| Press seed 2 | 0.0% | — | 0.0% | 0.0% |
| Bottle slip and recovery at 5.5 degrees | Insufficient | 16.6% | 16.6% | 16.6% |
| Bottle opening with contact at 8.6 degrees | Insufficient | 10.0% | 10.0% | 10.0% |
| Tight bottle with contact at 8.6 degrees | Insufficient | 20.7% | 20.7% | 20.7% |
| Breakaway, centered regrasp and opening | Insufficient | 21.8% | 21.8% | 21.8% |
| Separate impacts at links 4 and 5 | 0.0% | — | 0.0% | 0.0% |
| Two simultaneous fingertip pairs | 0.0% | — | 0.0% | 0.0% |
| Right-handed turn with arm contact at 8 degrees | Insufficient | 12.6% | 12.6% | 12.6% |
| Rapid reversal during gripper slew | 3.2% | — | 3.2% | 3.1% |
| Nested grippers with a role swap | 2.7% | — | 2.7% | 2.7% |
| Direct finger contact during tube opening | Insufficient | 13.6% | 13.6% | 13.6% |
| One jaw on neck, cap and opposing finger | Insufficient | 16.2% | 16.2% | 16.2% |
| Tight tube with a direct finger collision | Insufficient | Insufficient | Insufficient | 23.7% |
| Tight bottle with three loads on one jaw during breakaway | Insufficient | 28.5% | 28.5% | 28.5% |
| Tight tube near miss with a 1 mm higher grip | Insufficient | Insufficient | Insufficient | 23.7% |
| Tight tube rim, cap and opposite finger under the seal brake | Insufficient | Insufficient | Insufficient | 25.0% |
| Rim catch and regrasp | Insufficient | 30.0% | 30.0% | 30.0% |
| 9 degree slip | Insufficient | 16.3% | 16.3% | 16.3% |
| Jammed prefix | Insufficient | 28.1% | 28.1% | 27.9% |

### How much time would a solver change have to save?

Of the 18 workloads that missed 2× and have per-step solver records, 16 would still miss if every command using the arm-pair solver took zero time. Even eliminating the time of all commands in the five groups together would leave 7 outside the budget.

The table gives the smallest uniform savings, in whole microseconds per eligible physics step, needed to meet throughput, p95 and backlog in all three unpaced runs. Each column changes one group at a time. All steps includes all eight steps per command. The other groups use actual solver decisions in a separate replay of the same commands and can overlap. A step with multiple large mesh queries counts once.

These are optimistic estimates. Command times can fall to zero, even if only one of the eight steps is eligible. All time outside commands stays fixed. Insufficient means this model fails even at zero duration for every eligible command. A dash means there were no eligible steps or no solver trace. The table omits workloads that passed all three runs.

| Workload | All steps | Arm pair | Seal | Compliant | Over 32 endpoints | Large mesh | Any of the five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bottle slip and recovery at 5.5 degrees | 423 | Insufficient | — | — | — | — | Insufficient |
| Original bottle opening | 135 | — | — | — | — | — | — |
| Bottle opening with contact at 8.6 degrees | 237 | Insufficient | — | — | — | — | Insufficient |
| Tight bottle with contact at 8.6 degrees | 558 | Insufficient | Insufficient | 558 | — | Insufficient | 558 |
| Breakaway, centered regrasp and opening | 595 | Insufficient | Insufficient | 595 | — | Insufficient | 595 |
| Right-handed opening, seed 3 | 230 | — | — | — | — | — | — |
| Right-handed turn with arm contact at 8 degrees | 300 | Insufficient | — | — | — | — | Insufficient |
| Rapid reversal during gripper slew | 65 | 65 | 65 | 65 | — | — | 65 |
| Nested grippers with a role swap | 57 | 57 | 57 | 57 | — | — | 57 |
| Tight tube opening | 479 | — | Insufficient | 479 | — | — | 479 |
| Wrist self-contact and release | 357 | — | — | — | — | — | — |
| Tube opening | 220 | — | — | — | — | — | — |
| Direct finger contact during tube opening | 335 | Insufficient | — | — | — | Insufficient | Insufficient |
| One jaw on neck, cap and opposing finger | 402 | Insufficient | — | — | — | Insufficient | Insufficient |
| Tight tube with a direct finger collision | 654 | Insufficient | Insufficient | 654 | — | Insufficient | 654 |
| Tight bottle with three loads on one jaw during breakaway | 841 | Insufficient | Insufficient | 841 | Insufficient | Insufficient | 841 |
| Tight tube near miss with a 1 mm higher grip | 653 | Insufficient | Insufficient | 653 | — | Insufficient | 653 |
| Tight tube rim, cap and opposite finger under the seal brake | 703 | Insufficient | Insufficient | 703 | — | Insufficient | 703 |
| Tube lift seed 0 | 12 | — | — | — | — | — | — |
| Rim catch and regrasp | 926 | Insufficient | Insufficient | 926 | Insufficient | Insufficient | 926 |
| 9 degree slip | 403 | Insufficient | — | — | — | — | Insufficient |
| Jammed prefix | 803 | Insufficient | Insufficient | 803 | Insufficient | — | 803 |
### Where the solver spends time

Separate instrumented runs recorded 98,480 physics steps. A diagnostic adapter placed CUDA events on the physics stream. The three GPU binaries matched the timed build. The replay input, outcome, solver decisions and final state were checked independently. All speed claims above exclude this extra instrumentation.

Use `profile/commands.csv` in the report to inspect GPU intervals at each command. Join it to `command-timings.csv` on workload and command. The interactive profile links the longest solver interval to the same command in the playback timeline.

The first two columns of times show mean milliseconds per command in the three regular trials and in the separate probe. The next columns show mean times from the probe across eight steps per command. The outside-solver column subtracts only the solver time from the instrumented command duration. The last column estimates the smallest uniform cut to the measured solver interval alone that could meet all three timing checks on all three ordinary runs. It assumes the savings transfer directly, with no change in any other interval.

| Workload | Regular (ms) | Probe (ms) | Mesh pairs to emission (ms) | Inspection to solver (ms) | Solver (ms) | Outside solver (ms) | Needed cut to solver |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 13.668 | 13.801 | 0.895 | 0.212 | 5.998 | 7.802 | 0.0% |
| Jammed prefix | 17.444 | 17.700 | 1.323 | 0.212 | 7.923 | 9.778 | 60.7% |
| Rim catch and regrasp | 18.779 | 18.846 | 1.726 | 0.205 | 8.838 | 10.008 | 71.3% |
| Tight bottle with three loads on one jaw during breakaway | 19.270 | 19.391 | 1.699 | 0.206 | 9.423 | 9.968 | 65.1% |
| Tight tube rim, cap and opposite finger under the seal brake | 18.764 | 18.906 | 1.581 | 0.211 | 8.969 | 9.937 | 55.0% |
| Tight bottle with contact at 8.6 degrees | 18.043 | 18.146 | 1.428 | 0.205 | 8.517 | 9.629 | 47.2% |
| Bottle opening with contact at 8.6 degrees | 16.166 | 16.319 | 1.291 | 0.198 | 8.050 | 8.269 | 21.6% |

A dash means that one or more marker pairs did not yield a time on a single stream. The mesh and inspection intervals can belong to different streams. Their times should not be added. The inspection interval includes reading back the contact plan and the host synchronization. Events measure elapsed time between launches and can include waiting. A budget estimate is not a measured speedup.

For each workload, the next table identifies the solver path that used the most solver time on commands that exceeded 16.67 ms in all three ordinary runs. Each physics step counts once. The percentage uses the solver intervals on those commands as its denominator. The last column asks how much that single path would need to improve if all other work stayed fixed. “Insufficient” means the workload would still miss the target even with zero time on that path.

| Workload | Repeatedly slow commands | Leading path and moving endpoints | Share | Median per step (µs) | Needed cut to path |
| --- | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 0 | — | — | — | — |
| Jammed prefix | 524 | Extended, 1–8 | 62.9% | 1064.2 | Insufficient |
| Rim catch and regrasp | 2,119 | Extended, 1–8 | 50.0% | 1067.6 | Insufficient |
| Tight bottle with three loads on one jaw during breakaway | 1,984 | Extended, 17–32 | 45.7% | 1281.8 | Insufficient |
| Tight tube rim, cap and opposite finger under the seal brake | 1,916 | Extended, 1–8 | 90.7% | 1194.7 | Insufficient |
| Tight bottle with contact at 8.6 degrees | 1,836 | Extended, 1–8 | 98.4% | 1143.9 | Insufficient |
| Bottle opening with contact at 8.6 degrees | 635 | Standard, 1–8 | 100.0% | 1080.3 | 21.6% |

The median covers every invocation of the named path. Each arm-to-arm constraint contributes two moving endpoints. Contact with a rigid body contributes one. In the standard kernel, arm pairs can run in a separate block when they are the only moving endpoints. The extended kernel handles drives, compliant rows and lists of more than 20 endpoints. Each interval includes all concurrent blocks in the launch.

#### Could a faster solver alone fit every command into 16.67 ms?

This estimate uses each command’s longest measured duration across three ordinary trials and the scheduled 2× trial. It assumes punctual starts and a uniform percentage cut to the solver time measured in the separate probe. The last column shows the largest remaining duration after crediting the entire solver interval. Actual execution can also incur scheduling delays.

| Workload | Commands over budget | Still over with solver removed | Cut for all commands | Cut outside episode ending | Largest remainder, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Press seed 0 | 0 | 0 | 0.0% | 0.0% | 8.837 |
| Jammed prefix | 524 | 0 | 68.1% | 68.1% | 13.149 |
| Rim catch and regrasp | 2,119 | 1 | Insufficient | 90.3% | 18.652 |
| Tight bottle with three loads on one jaw during breakaway | 1,984 | 1 | Insufficient | 90.1% | 18.281 |
| Tight tube rim, cap and opposite finger under the seal brake | 1,916 | 1 | Insufficient | 77.2% | 19.583 |
| Tight bottle with contact at 8.6 degrees | 1,836 | 1 | Insufficient | 61.3% | 18.627 |
| Bottle opening with contact at 8.6 degrees | 733 | 1 | Insufficient | 37.8% | 16.813 |

The full comparison includes the automatic reset. The adjacent diagnostic removes that one command only when it ended an episode. Both estimates keep the last command of every unfinished probe.

#### Which intervals changed under identical actuator targets?

Each value gives the tight task minus the standard task, in milliseconds per command. A positive value means the tight task took longer. The regular column averages the three uninstrumented passes. The other time columns use the event probes. The release group includes the entire command containing the last positive brake limit. The final shared command is excluded because it contains an episode ending.

| Opening and phase | Commands | Regular | Probe | Solver | Outside solver | Tight drive steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bottle opening with contact at 8.6 degrees · Through release | 776 | +1.435 | +1.475 | +0.407 | +1.068 | 6,204 |
| Bottle opening with contact at 8.6 degrees · After release | 1,335 | +2.133 | +2.031 | +0.502 | +1.530 | 0 |

| Opening and phase | Pairs | Inspection | Solver |
| --- | ---: | ---: | ---: |
| Bottle opening with contact at 8.6 degrees · Through release | -0.155 | +0.014 | +0.407 |
| Bottle opening with contact at 8.6 degrees · After release | +0.306 | +0.003 | +0.502 |

Pairs covers mesh pair generation through the start of contact emission. Inspection ends when the solver launches. Only intervals with both markers on the same stream throughout each comparison are shown. The outside-solver time includes host work and waits. Matching the actuator targets leaves task logic and contact histories free to differ. The measurements cannot isolate the cost of the brake code alone.


### Live policies

Each policy received the simulated state and chose its own actions. The commands were checked after the simulation finished. All camera streams were disabled. The rates include policy computation.

The viewer publishes world positions with five decimal places in metres. All 10,039 published vessel positions matched the corresponding stock fetch after applying that same rounding. The full physics trace comparisons above use the original precision.

| Policy | Rate | p95 ms | Max ms | Late at 1× | 2× delay ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| lift tube, seed 0 | 2.233× | 17.36 | 26.95 | 0 | 51.90 |
| lift tube, seed 21 | 2.248× | 16.84 | 26.75 | 0 | 11.06 |
| lift bottle, seed 0 | 2.244× | 16.37 | 25.27 | 0 | 8.61 |
| pick place tube, seed 0 | 2.075× | 17.39 | 29.12 | 0 | 203.77 |
| pick place bottle, seed 0 | 2.100× | 17.28 | 26.87 | 0 | 89.78 |
| open bottle, seed 0 | 1.971× | 18.82 | 58.84 | 1 | 1,186.06 |
| open bottle, seed 3 | 1.965× | 19.20 | 76.11 | 1 | 1,391.63 |
| open tube, seed 0 | 1.946× | 19.23 | 48.44 | 1 | 2,134.40 |

The live policies completed their tasks and produced the same commands as the recorded inputs. These timing results apply to the tested simulator, tasks and GPU. They do not establish a deadline guarantee with cameras, a headset or a physical controller.

## Reproduce the comparison

Follow the [build and GPU reservation instructions](README.md#start-here) first. Use an empty cache for a new set of results and the matching accelerator checkout. Set `VRLB` and `MRROBO` to the matching checkouts for command generation. The host directory named by `EHSBENCH_HOST_CACHE` appears inside the container as `.cache`. Both command generation and the archive comparison use the container’s CPU environment.

```bash
export EHSBENCH_HOST_CACHE="$(mktemp -d "$HOME/.cache/contact-test.XXXXXXXX")"
export ISAAC_ACCELERATOR_CROSS_ARM=1
unset ISAAC_ACCELERATOR_SEAL EHSBENCH_PHYSX
tools/realtime/docker.sh --build --with-tests
tools/realtime/docker.sh --contact-probe .cache/press.npz
tools/realtime/docker.sh --contact-probe .cache/press1.npz --seed 1
tools/realtime/docker.sh --contact-probe .cache/press2.npz --seed 2
tools/realtime/docker.sh --contact-probe .cache/fingers.npz --fingers
tools/realtime/docker.sh --contact-probe .cache/forearm.npz --forearms
```

After reserving the GPU, run the native tests. For each case, the function below records plain Isaac Sim, repeats the plain run, compares the accelerated replay and checks all archive payloads offline. The accelerated run also writes a separate file with one row of solver counters per 240 Hz step. The offline check binds that file to the replay by hashing all of the replay arrays, then checks the contact loads against the solver decisions at those same steps.

```bash
tools/realtime/docker.sh --test-kernels
compare_contact() (
    name=$1
    kind=$2
    repo=${3:-.}
    stock=".cache/$name-stock.npz"
    repeat=".cache/$name-repeat.npz"
    replay=".cache/$name-fast.npz"
    stats=".cache/$name-stats.npz"
    status=0
    (cd "$repo" && tools/realtime/docker.sh --baseline --commands ".cache/$name.npz" \
        --require-contact "$kind" --save "$stock") || exit $?
    (cd "$repo" && tools/realtime/docker.sh --baseline --reference "$stock" \
        --require-contact "$kind" --save "$repeat") || status=$?
    test -s "$EHSBENCH_HOST_CACHE/$name-repeat.npz" || exit 2
    (cd "$repo" && tools/realtime/docker.sh --reference "$stock" --require-contact "$kind" \
        --save "$replay" --save-contact-stats "$stats") || status=$?
    tools/realtime/docker.sh --contact-audit "$stock" "$replay" \
        --require-contact "$kind" --solver-stats "$stats" || status=$?
    exit "$status"
)
compare_contact press cross
compare_contact fingers fingers
compare_contact forearm forearms
tools/realtime/vr-docker.sh --benchmark --task open_bottle --seed 0 --save-commands .cache/open.npz --camera-hz 0 --cameras
tools/realtime/docker.sh --contact-probe .cache/turn.npz --opening .cache/open.npz \
    --tilt-at 842 --radius 24 --degrees 8.6
compare_contact turn turning
tools/realtime/vr-docker.sh --benchmark --task open_bottle --seed 3 --save-commands .cache/other.npz --camera-hz 0 --cameras
tools/realtime/docker.sh --baseline --commands .cache/other.npz --audit-contacts --save .cache/other-stock.npz
tools/realtime/docker.sh --reference .cache/other-stock.npz --save .cache/other-fast.npz --save-contact-stats .cache/other-stats.npz
tools/realtime/docker.sh --contact-audit .cache/other-stock.npz .cache/other-fast.npz --solver-stats .cache/other-stats.npz
tools/realtime/docker.sh --contact-probe .cache/turn3.npz --opening .cache/other.npz \
    --tilt-at 855 --radius 24 --degrees 8 --holder left
compare_contact turn3 turning
for angle in 5.5 9; do
    tools/realtime/docker.sh --contact-probe ".cache/tilt$angle.npz" \
        --opening .cache/open.npz --tilt-at 855 --degrees "$angle"
    compare_contact "tilt$angle" mixed
done
```

For ordinary task coverage, record a scripted lift and the untouched opening with the default force views. These reference files keep their original sensor layout when replayed.

```bash
tools/realtime/docker.sh --baseline --scripted --trace-forces --save .cache/lift-stock.npz
tools/realtime/docker.sh --baseline --commands .cache/open.npz --trace-forces --save .cache/plain-stock.npz
for name in lift plain; do
    tools/realtime/docker.sh --reference ".cache/$name-stock.npz" --save ".cache/$name-fast.npz"
    tools/realtime/docker.sh --contact-audit ".cache/$name-stock.npz" ".cache/$name-fast.npz"
done
```

The seed-zero right hand holds the vessel. The perturbation rotates that wrist around the closing axis and solves IK at the original pinch center. A tilt on its own preserves the full sequence and both gripper commands. A new model or policy can change which links collide. The coverage check fails if they miss. Without `--tilt-at`, the generator instead expects an opening recorded with `--audit-contacts`, finds a loaded turn, steers both wrists closer and ends shortly after the stroke.

Time each case separately with `tools/realtime/docker.sh --commands .cache/press.npz --target-rate 2 --report-ticks`. This command exits nonzero on a missed target. Passing requires the complete input, sufficient aggregate throughput, p95 within budget and a peak backlog no larger than one target period. Unused time before a stall cannot cancel later backlog. Repeat across launches and seeds. A timing run alone cannot establish fidelity. With command files, `--report-ticks` hashes the task, seed and executed command prefix after the timer stops. Verify that `command_sha256` matches the replay input before aligning timing and contact data.

### Touch the other gripper while turning the cap

Generate these joint targets in the live checkout. Each motion starts from the task's sampled layout. The tube uses seed 0, the bottle uses 25 and the tight bottle uses 3. Both hands approach by inverse kinematics. The left holds the vessel and the right turns the cap. Without `--regrip`, the probe ends after the first stroke. With it, the right hand opens, clears the rim, turns back and closes for another stroke. Only the environment can declare success.

```bash
tools/realtime/docker.sh --contact-probe .cache/pinchtube.npz --tube-pinch --regrip --limit 1963
tools/realtime/docker.sh --contact-probe .cache/pinchneck.npz --neck-pinch --regrip --limit 1979
tools/realtime/docker.sh --contact-probe .cache/sealtube.npz --tube-pinch --tight --regrip --limit 1963
tools/realtime/docker.sh --contact-probe .cache/sealhigh.npz --tube-pinch --higher-grip --tight --regrip
tools/realtime/docker.sh --contact-probe .cache/sealrim.npz --tube-pinch --rim-grip --tight --regrip --limit 2234
tools/realtime/docker.sh --contact-probe .cache/sealneck.npz --neck-pinch --tight --regrip --limit 2296
tools/realtime/docker.sh --contact-probe .cache/sealneckfull.npz --neck-pinch --tight --regrip
unset ISAAC_ACCELERATOR_SEAL
compare_contact pinchtube finger_turn
compare_contact pinchneck three_way
(
    set -e
    export ISAAC_ACCELERATOR_SEAL=1
    compare_contact sealtube finger_turn ../ehsbench-feedback
    compare_contact sealhigh finger_turn ../ehsbench-feedback
    compare_contact sealneck braked_three_way ../ehsbench-feedback
    compare_contact sealrim braked_three_way ../ehsbench-feedback
)
```

The last check uses the tight tube rim grip. Its unfiltered net forces can differ even between stock runs. The function saves the stock repeat, checks the accelerated replay separately and returns a nonzero status on any changed byte in either comparison. To record repeated sensor readings independently, use the archived `rimProbe.npz` (the first 560 commands) in the same cache or generate it from the full sequence. Run this check from the feedback checkout during the booked GPU slot.

```bash
tools/realtime/docker.sh --baseline --repeat-force-views \
    --commands .cache/rimProbe.npz --physics-trace --trace-forces \
    --audit-contacts --require-contact braked_three_way --save .cache/rimViewProbe.npz \
    --first-sample 4224 --stop-sample 4480 --reads 256 --readbacks .cache/rimReads.npz
```

For the second stock diagnostic, add `--full-frame` to the same command and use `.cache/rimFullProbe.npz` and `.cache/rimFullReads.npz` as outputs. It refreshes the joints, body poses and all sensor views in the ordinary trace order. Both diagnostics retain the same eight contact fields.

To repeat the measurement with the selected accelerator, use the same input and separate output names.

```bash
ISAAC_ACCELERATOR_SEAL=1 ISAAC_ACCELERATOR_CROSS_ARM=1 \
    tools/realtime/docker.sh --repeat-force-views --expect-accelerated \
    --commands .cache/rimProbe.npz --physics-trace --trace-forces \
    --audit-contacts --require-contact braked_three_way --save .cache/releaseRimViewProbe.npz \
    --save-contact-stats .cache/releaseRimViewProbe-stats.npz \
    --first-sample 4224 --stop-sample 4480 --reads 256 --readbacks .cache/releaseRimReads.npz
```

For the full three-read test, use `--commands .cache/sealrim.npz --first-sample 0 --stop-sample 17872 --reads 2` on each backend. Use `rimSequence.npz` and `rimSequenceReads.npz` as the stock output names. For the selected build, use `releaseRimSequence.npz`, `releaseRimSequenceReads.npz` and `releaseRimSequence-stats.npz`. Keep the same contact options. All files go under `.cache/`.

The diagnostic records the usual sample first, then rereads the force views before advancing physics. The recorded step counts must stay equal. Use the offline report's `--require-exact` option to fail on any difference between the primary stock and accelerated traces.

The higher grip raises the initial left-hand target by 1 mm and lowers it by an extra millimetre during the first regrasp. The right-hand trajectory is unchanged through the common prefix. Compare both the recorded contact loads and the final task outcome. A turn can leave the cap attached. The rim grip is a separate test. It raises the holder to 94 mm with a 2 mm lateral offset and 2° roll, then lowers it 11 mm on the first regrasp. The initial stroke turns the wrist 88° and six more strokes follow. Check that one finger loads the tube, its cap and the opposing hand at the same time while the seal limit is positive.

The `continuous_turns` field describes the longest interval for each contact condition. Throughout the interval the same opposing finger pair must stay above 0.5 N, the same hand must keep both jaws loaded on the seated cap, and the other hand must keep both jaws loaded on the vessel. Each step must advance the relative angle at more than 0.05 rad/s. The three-way checks also keep the identity of the finger touching both objects fixed. The braked check requires a positive seal limit at every step. Ties use the earliest interval. The original pass criteria use signed movement across all qualifying samples, so any backward slip counts.

The standalone limits above reproduce the executed command counts for a fresh scene. Use the full input for a sequence of resets because success can occur on a different command.

### Check the 2× control deadline

Run both checks in the same booked slot. The unpaced benchmark measures throughput, p95 and maximum accumulated delay. The paced benchmark sets absolute deadlines every 16.67 ms. The controller sleeps when ahead, executes all eight substeps when late and records actual completion times. The paced check returns a nonzero status if the maximum lag exceeds one requested period. Use `--pace` alone for a 1× clock.

```bash
tools/realtime/docker.sh --commands .cache/turn.npz --target-rate 2 --report-ticks \
    --save-final-state .cache/turn-unpaced-end.npz
tools/realtime/docker.sh --commands .cache/turn.npz --pace-rate 2 --report-ticks --require-realtime \
    --save-final-state .cache/turn-paced-end.npz
```

The optional `--save-final-state` flag records the final control snapshot and outcome after timing and solver accounting finish. It adds no per-step reads. Use a new output name for each invocation. Compare `final_state_sha256` across timing runs. The offline `final_snapshots.py` check also compares every array against the last control sample of the corresponding stock trace. The final physics fetch precedes any automatic reset. The control snapshot uses the same episode-boundary convention as `--save`.

With `--report-ticks`, a paced run also reports `deadlines`. Check that
`work_over_period`, `carried_delay` and `delayed_start` sum to `late_ticks`.
The first counts commands that took longer than their entire period.
The second counts additional misses where the previous finish already
left too little time. The last counts misses that required an extra delay
before starting. Loop overhead and wake-up delay can both contribute.
The field `work_only_peak_ms` estimates peak lateness using the same
command durations and starting as soon as the schedule and previous
completion allow. Use `max_lag_ms` for the observed peak.

For the speedup comparison, run the same input once in plain Isaac Sim
and repeat the unpaced accelerated command above in three fresh processes.
Use the feedback checkout for tight tasks. Keep trace recording and
camera capture off in both cases.

```bash
tools/realtime/docker.sh --baseline --commands .cache/turn.npz --target-rate 2 --report-ticks \
    --save-final-state .cache/turn-stock-end.npz
```

Each invocation prints a benchmark record even when it exits with a
missed speed target. Compare `task`, `seed`, `command_sha256`, `ticks`,
`physics_steps`, `done` and `success` before dividing the median
accelerated rate by the stock rate. The command digest covers the
executed prefix, so the check also catches an early stop. Check the
recorded length against the requested input separately.

### Recreate the longer task runs

The archived `commands/` files include lift, pick-and-place and opening trajectories for both containers. All inputs have 14 joint targets at 30 Hz. To regenerate a policy from an empty cache, run the command below with the matching task and seed. The archive also includes seed 21 of `lift_tube` and the independent wrist-stop sequence. Use distinct filenames for the generated commands and the pose-and-force traces.

```bash
tools/realtime/vr-docker.sh --benchmark --task open_tube --seed 0 \
    --save-commands .cache/tubeopen.npz --camera-hz 0 --cameras
tools/realtime/docker.sh --baseline --commands .cache/tubeopen.npz --trace-forces --save .cache/tubeopen-stock.npz
tools/realtime/docker.sh --reference .cache/tubeopen-stock.npz --save .cache/tubeopen-fast.npz
tools/realtime/docker.sh --contact-audit .cache/tubeopen-stock.npz .cache/tubeopen-fast.npz
tools/realtime/vr-docker.sh --benchmark --task open_tube --seed 0 \
    --reference-commands .cache/tubeopen.npz --save-timing .cache/tubeopen-policy.npz --camera-hz 0 --cameras
```

The standard tube completed in 3,023 commands. Stock `open_tube_tight` reached success one tick earlier on the same trajectory. The tight command file contains the exact first 3,022 commands and the tight task identifier. For that file use both switches in the feedback checkout and `--audit-contacts` in place of `--trace-forces` when recording the baseline. For the torque probes, compare the dedicated 328-step traces below.

## Coverage and fallback

- The extra audit views observe links 1–6, the palm and both jaws on each side. A cross event requires more than 0.5 N of normal force between opposing bodies. The `cross` gate needs at least eight such physics steps. The `pairs` list identifies each loaded link pair and its first, last and peak-force samples, indexed from zero. A pair can lose contact between the first and last samples.
- `fingers` requires eight or more physics steps with two disjoint loaded finger pairs between the two grippers. This excludes one jaw touching both opposing jaws.
- `nested` requires eight such steps for each outer hand. On each step, the smaller of the two measured outer slider displacements must exceed the larger inner displacement by at least 8 mm. This checks the measured jaw positions as the motors slew. A rapid reversal can still have two loaded pairs while the same gripper remains wider.
- `forearms` requires eight or more steps each of isolated link 4 against link 4 and isolated link 5 against link 5. Any other loaded cross-arm pair excludes that sample.
- `mixed` needs at least four forward-turning steps and 0.01 radians of summed forward rotation while the arms collide and opposite hands load the vessel and cap. At least one jaw per hand must exceed 0.5 N. Cap twist is measured relative to the moving vessel. Samples more than 3 mm off axis, 5.5 mm from the initial height or slower than 0.05 radians per second do not count toward forward motion.
- `turning` needs at least four forward-turning samples during a two-jaw pinch on each object. Signed motion must reach 0.01 radians both while all four jaws are loaded and across the broader loaded interval. This counts backward slip. Measured task success remains a separate outcome.
- `finger_turn` requires the two opposed fingers to load each other above 0.5 N while both hands maintain the four-jaw pinch. The cap must advance on at least four of these 240 Hz steps and accumulate at least 0.01 rad of signed rotation over all of them. The `turning` requirements also apply.
- `three_way` further requires the very same finger to load the opposite finger, cap and vessel on a single step. Each of the three loads must exceed 0.5 N. Those steps must again include four forward steps and 0.01 rad of net progress. Count each step once even when multiple jaws qualify.
- `braked_three_way` also requires a nonzero seal limit on those steps, the same progress thresholds during the overlap and the `jam` conditions. The solver check requires both the arm contact and seal paths on each credited step. A configured seal limit does not measure applied torque.
- `breakaway` requires the four-jaw pinch with a nonzero seal torque limit, at least four forward steps and 0.01 radians of signed progress during those contacts. The accelerated check counts samples where both the cross-arm and drive paths ran together. It also checks signed progress across all qualifying samples, including fallback. The torque limit is a configured ceiling. Actual torque can be smaller.
- `jam` adds a stricter requirement to `breakaway`. One jaw must simultaneously exceed 0.5 N against both the cap and the vessel. During those samples the cap must still advance on at least four steps and gain at least 0.01 radians in total. The two reported force peaks can occur at different times.
- Accelerated coverage requires fused cross-arm samples. Compare `cross` to `cross_fused` and `mixed` to `mixed_fused`. A solver candidate can have zero force.
- The two opt-ins default to off. A contact between arms uses two endpoints and one solve in SDK body order. Either switch admits up to 64 endpoints. The 48 KiB shared buffer fits 20–45 moving endpoints, depending on the number of static patches. When the group exceeds this space, the solver reads the SDK rows directly within the fused iterations. Larger layouts, conflicting slots and unsupported constraints fall back.
- Enable `ISAAC_ACCELERATOR_SEAL=1` with the matching torque-limited scene. It supports one unbreakable angular damper with no positional bias, linear component or velocity target. For groups that fit, the cache uses the SDK spring calculation for both the active test and impulse update. Larger groups use the full SDK contact routines. Other drive types retain the original PhysX iteration sequence. Rebuild the host adapter and GPU kernels together.

The seed 3 bottle starts on the opposite side of the table. Use `--holder left` to tilt the vessel hand and leave the turning right hand untouched. The default is `--holder right` for the seed 0 bottle. The two actions differ only within the tilt window on the six joints of the selected arm.

## Tight seal checks

On each tight-model substep, the controller reads the vessel and cap in
one call when the ordered body paths have been validated. It still runs
the original twist, unwrapping and torque calculation before advancing the
physics. If the scene cannot provide the ordered view, it uses the two
individual reads. During an accelerated contact audit, `seal_pose_checks`
counts bitwise comparisons of the combined pair against those individual
reads. A disagreement stops the replay before the brake is updated.
Timing runs do not perform the duplicate reads.

The two interleaving probes use the compliant pads with seed 3. In `rapid` the targets reverse sooner than the motors can follow. In `nested` the jaws have time to exchange roles between passes. Both include approach, opposing loads and withdrawal. These are simulation stress tests. They do not attempt a task success.

The separate feedback checkout supplies the tight model, the physical torque probes and the reset checks. Use the same private cache and build as above. Generate the sequences in the live checkout. For a tilted opening, `--tight` changes the task identifier and preserves the wrist and gripper commands. A tight neck pinch uses a separate approach that seats the partially closed jaws on the rim. The `--limit` option truncates the sequence after the perturbation. Set both switches before launching in the feedback checkout. The `--baseline` launcher bypasses the accelerator regardless of these settings.

```bash
tools/realtime/docker.sh --contact-probe .cache/rapid.npz --rapid --seed 3
tools/realtime/docker.sh --contact-probe .cache/nested.npz --nested --seed 3
tools/realtime/docker.sh --contact-probe .cache/tight.npz --opening .cache/open.npz \
    --tilt-at 842 --radius 24 --degrees 8.6 --tight
tools/realtime/docker.sh --contact-probe .cache/pad.npz --opening .cache/open.npz \
    --tilt-at 855 --degrees 9 --tight --limit 935
tools/realtime/docker.sh --contact-probe .cache/jam.npz --opening .cache/open.npz \
    --tilt-at 760 --radius 34 --degrees 8.2 --tight --approach-yaw 90 --limit 800 --catch-rim
tools/realtime/docker.sh --contact-probe .cache/center.npz --opening .cache/open.npz \
    --tilt-at 760 --radius 34 --degrees 7.2 --tight --approach-yaw 94 --limit 800
tools/realtime/docker.sh --contact-probe .cache/regrip.npz --opening .cache/open.npz \
    --tilt-at 760 --radius 34 --degrees 7.2 --tight --approach-yaw 94 --limit 800 --regrip
tools/realtime/docker.sh --contact-probe .cache/recover.npz --opening .cache/open.npz \
    --tilt-at 760 --radius 34 --degrees 8.2 --tight --approach-yaw 90 --limit 800 --catch-rim --regrip
export ISAAC_ACCELERATOR_CROSS_ARM=1 ISAAC_ACCELERATOR_SEAL=1
(
    set -e
    cd ../ehsbench-feedback
    for name in rapid nested; do
        kind=fingers
        if [[ "$name" == nested ]]; then kind=nested; fi
        tools/realtime/docker.sh --baseline --commands ".cache/$name.npz" --require-contact "$kind" --save ".cache/$name-stock.npz"
        tools/realtime/docker.sh --reference ".cache/$name-stock.npz" --require-contact "$kind" --save ".cache/$name-fast.npz" --save-contact-stats ".cache/$name-stats.npz"
    done
    tools/realtime/docker.sh --baseline --commands .cache/tight.npz --require-contact turning --save .cache/tight-stock.npz
    tools/realtime/docker.sh --reference .cache/tight-stock.npz --require-contact turning --save .cache/tight-fast.npz --save-contact-stats .cache/tight-stats.npz
    tools/realtime/docker.sh --baseline --commands .cache/pad.npz --audit-contacts --require-contact mixed --save .cache/pad-stock.npz
    tools/realtime/docker.sh --reference .cache/pad-stock.npz --require-contact mixed --save .cache/pad-fast.npz --save-contact-stats .cache/pad-stats.npz
    for name in jam center regrip recover; do
        tools/realtime/docker.sh --baseline --commands ".cache/$name.npz" --require-contact jam --save ".cache/$name-stock.npz"
        tools/realtime/docker.sh --reference ".cache/$name-stock.npz" --require-contact jam --save ".cache/$name-fast.npz" --save-contact-stats ".cache/$name-stats.npz"
    done
    for model in bottle tube; do
        tools/realtime/docker.sh --baseline --trace-tight-cap --task "open_${model}_tight" --save ".cache/$model-stock.npz"
        tools/realtime/docker.sh --trace-tight-cap --task "open_${model}_tight" --save ".cache/$model-fast.npz"
    done
)
tools/realtime/docker.sh --contact-audit .cache/rapid-stock.npz .cache/rapid-fast.npz --require-contact fingers --solver-stats .cache/rapid-stats.npz
tools/realtime/docker.sh --contact-audit .cache/nested-stock.npz .cache/nested-fast.npz --require-contact nested --solver-stats .cache/nested-stats.npz
tools/realtime/docker.sh --contact-audit .cache/tight-stock.npz .cache/tight-fast.npz --require-contact turning --solver-stats .cache/tight-stats.npz
for name in jam center regrip recover; do
    tools/realtime/docker.sh --contact-audit ".cache/$name-stock.npz" ".cache/$name-fast.npz" --require-contact jam --solver-stats ".cache/$name-stats.npz"
done
tools/realtime/docker.sh --contact-audit .cache/pad-stock.npz .cache/pad-fast.npz --require-contact mixed --solver-stats .cache/pad-stats.npz
for name in bottle tube; do
    tools/realtime/docker.sh --contact-audit ".cache/$name-stock.npz" ".cache/$name-fast.npz"
done
unset ISAAC_ACCELERATOR_SEAL
```

The opening prefixes end at command 800, before the wrist stop. One catches the rim and the other tracks the cap center. Neither prefix tests full task completion. With `--regrip`, the command generator holds the wrist still for 48 ticks, opens the jaws after 12 ticks, returns over 100 ticks using inverse kinematics and resumes the original sequence at command 665. This makes a 2,395-command opening attempt. Check success separately from contact coverage. The separate torque probe applies equal and opposite impulses on each side of the breakaway thresholds and checks that resetting restores the brake. A passing threshold assertion alone cannot certify parity. Compare the full traces too.

### Replay multiple episodes in one simulator

Run the following in Bash after generating the inputs above. Use a new output directory for each series. Each invocation opens one scene, resets it before every file, and saves all eight physics samples per command. The accelerated invocation compares every episode with its counterpart in the stock process. The default check rejects any shortened run. The following examples opt in to `--allow-early-success`. Both simulators receive the entire input. A shorter run then requires a successful terminal event on the same command in both runs, no timeout, and exact agreement on every executed frame. The check binds the unused commands too, using the requested input digest from the stock JSON summary. Repeating the first file at the end also makes it possible to check reproducibility within one backend.

From the live checkout, with the cross-arm option enabled, run these two series.

```bash
compare_series() {
    local name=$1
    shift
    tools/realtime/docker.sh --baseline --reset-series --allow-early-success --trace-settle --output ".cache/$name-stock" "$@" &&
    tools/realtime/docker.sh --reset-series --allow-early-success --trace-settle --output ".cache/$name-fast" --compare ".cache/$name-stock" "$@"
}
unset ISAAC_ACCELERATOR_SEAL
export ISAAC_ACCELERATOR_CROSS_ARM=1
compare_series hands .cache/{press,fingers,forearm,press2,press}.npz
compare_series opening .cache/{turn,turn3,turn}.npz
```

In the same shell, switch to the feedback checkout and use the same cache to test the brake.

```bash
export ISAAC_ACCELERATOR_SEAL=1
compare_series brake .cache/{jam,rapid,nested,center,jam}.npz
compare_series neck .cache/sealneckfull.npz .cache/sealneckfull.npz
unset ISAAC_ACCELERATOR_SEAL
```

Each directory contains numbered episode traces and JSON summaries. With `--trace-settle`, the `settle-*.npz` archives preserve all 120 physics steps in the half second before the first command. They include the force channels and, for the tight cap, the resistance limit. Any mismatch fails the run. The accelerated process also saves a separate solver statistics archive per episode. File order and reset seeds matter. The task must stay the same throughout one sequence.
